package server

import (
	"context"
	"encoding/json"
	"errors"
	"log"
	"math"
	"net"
	"net/http"
	"net/netip"
	"sync"
	"time"

	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/types"
	"go-ws-server/pkg/util"

	"github.com/google/uuid"
	"github.com/gorilla/websocket"
	otellog "go.opentelemetry.io/otel/log"
)

// TODO move to constants.go
const (
	FULL_UPDATE_INTERVAL = 10 * 1000 * time.Millisecond
	// Time to keep inactive rooms before cleanup
	ROOM_CLEANUP_INTERVAL = 1 * time.Minute
	ROOM_INACTIVE_TIMEOUT = 10 * time.Minute
	// The same while a person is connected, who may only watch and so send nothing. It ends, so
	// that a forgotten tab does not hold a room forever. Training and stepped rooms do not have it
	ROOM_CONNECTED_INACTIVE_TIMEOUT = 4 * time.Hour
	// Time a room may go without a connection or activity of a person, whether bots play on
	// in it or nobody does. It leaves a person time to reload the page or get their connection
	// back. Training and stepped rooms have only ROOM_INACTIVE_TIMEOUT
	ROOM_UNATTENDED_TIMEOUT = 1 * time.Minute
	// Time a bot player may be in a room without a connection
	BOT_CONNECT_TIMEOUT = 30 * time.Second
	// Time a write to a WebSocket connection may take before the connection is closed
	WEBSOCKET_WRITE_TIMEOUT = 10 * time.Second
)

var upgrader = websocket.Upgrader{
	ReadBufferSize:  1024,
	WriteBufferSize: 1024,
	CheckOrigin: func(r *http.Request) bool {
		return true // Allow all origins for demo
	},
}

// GameUpdateQueueItem represents a request to update a game room
type GameUpdateQueueItem struct {
	RoomID string
	// Update is sent as it is, unless it is a full update without a Seq: that one asks
	// for the states at the time it is sent
	Update *types.GameUpdate
}

// SpectatorUpdateQueueItem represents a request to update spectators
type SpectatorUpdateQueueItem struct {
	RoomID string
}

// Connection represents a WebSocket connection
type Connection struct {
	ID         string
	connection *websocket.Conn
	RoomID     string
	PlayerID   string
	// isBot is whether the player is a bot player
	isBot      bool
	WriteMutex sync.Mutex
	// client is the client of the request that opened the connection, and the zero value
	// while the client limits are off
	client netip.Prefix
}

// writeLocked writes a message to the connection. A client that stopped reading blocks the write
// once the buffers are full, so one that takes longer than WEBSOCKET_WRITE_TIMEOUT closes the
// connection: its read goroutine then handles the disconnect, and the writes that wait for
// WriteMutex fail at once. The caller must hold WriteMutex.
func (c *Connection) writeLocked(message types.Message) error {
	if err := c.connection.SetWriteDeadline(time.Now().Add(WEBSOCKET_WRITE_TIMEOUT)); err != nil {
		return err
	}
	err := c.connection.WriteJSON(message)
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		// The writes after it get the same error, and find the connection closed
		if c.connection.Close() == nil {
			log.Printf("Closed connection %s: a write took longer than %v", c.ID, WEBSOCKET_WRITE_TIMEOUT)
		}
	}
	return err
}

// Server handles WebSocket connections and game state
type Server struct {

	// Message queue for room updates
	gameStateUpdateQueue chan GameUpdateQueueItem

	// Message queue for spectator updates
	spectatorUpdateQueue chan SpectatorUpdateQueueItem

	// Map of roomID -> connectionID -> connection
	connectionsByRoom map[string]map[string]*Connection

	// Map of roomID -> last activity time
	lastActivity map[string]time.Time

	// Map of roomID -> when a person was last seen in the room: by the cleanup, which finds
	// their connection, or by any activity of a person, as recordActivityLocked records it (a
	// connect or disconnect, a message, an HTTP join, action or change of settings). A room
	// without an entry gets one when the cleanup first sees it
	lastPersonConnected map[string]time.Time

	// Mutex for server-wide operations
	serverLock sync.Mutex

	// Track game rooms
	roomManager *RoomManager

	// trainingStepAPIEnabled marks a server for training: it allows stepped rooms, the
	// training step endpoint and accelerated rooms, and lifts MaxRooms
	trainingStepAPIEnabled bool

	// siem sends SIEM events, and nothing without WithLoggerProvider
	siem siemEvents

	// peers finds the rooms this server does not hold. It is nil without WithPeers
	peers *peers

	// limits are the client limits, and nil without WithClientLimits
	limits *clientLimits

	// botModels caches the Bot Service's models for GET /api/botModels
	botModels botModelsCache

	// newRoomCode draws a code for a new room. Tests replace it, to choose the codes
	newRoomCode func() string

	// beforeAddRoom, unless it is nil, is called before a created room is added. Tests set it
	// to change the rooms after HandleCreateGame has first checked them
	beforeAddRoom func()
}

// TrainingStepAPIEnvVar is the environment variable that does what WithTrainingStepAPI
// does when set to "true".
const TrainingStepAPIEnvVar = "TRAINING_STEP_API_ENABLED"

// MaxSteppedRooms is the most stepped rooms that may exist at once.
const MaxSteppedRooms = 256

// MaxRooms is the most rooms, not counting stepped ones, that may exist at once while the
// training step API is disabled.
const MaxRooms = 50

// maxRoomCodeDraws is the most codes a new room draws to find one that no other room has.
const maxRoomCodeDraws = 100

// errNoFreeRoomCode is the refusal of a room because every code it drew was taken.
var errNoFreeRoomCode = errors.New("no free room code")

// ServerOption customizes a Server at construction.
type ServerOption func(*Server)

// WithTrainingStepAPI enables or disables stepped rooms, the training step endpoint and
// accelerated rooms, which are training rooms with a tick multiplier above 1. They are
// disabled by default. Enabling them lifts MaxRooms.
func WithTrainingStepAPI(enabled bool) ServerOption {
	return func(s *Server) {
		s.trainingStepAPIEnabled = enabled
	}
}

// WithLoggerProvider makes the server send SIEM events to provider. Without it, or with nil,
// it sends none. The server emits them while it holds locks, so the provider must only
// queue them.
func WithLoggerProvider(provider otellog.LoggerProvider) ServerOption {
	return func(s *Server) {
		s.siem = newSIEMEvents(provider)
	}
}

// NewServer creates a new game server
func NewServer(opts ...ServerOption) *Server {
	server := &Server{
		gameStateUpdateQueue: make(chan GameUpdateQueueItem, 100), // Buffer size of 100
		spectatorUpdateQueue: make(chan SpectatorUpdateQueueItem, 100),
		connectionsByRoom:    make(map[string]map[string]*Connection),
		lastActivity:         make(map[string]time.Time),
		lastPersonConnected:  make(map[string]time.Time),
		roomManager:          NewRoomManager(),
		newRoomCode:          util.GenerateRoomCode,
	}
	for _, opt := range opts {
		opt(server)
	}
	if server.limits != nil {
		server.limits.onOver = server.siem.clientLimited
	}
	server.siem.serverStarted()

	// Start the update worker
	go server.runProcessGameUpdateQueue()

	// Start the spectator update worker
	go server.runProcessSpectatorUpdateQueue()

	// Start a periodic check to ensure all rooms get updated occasionally
	go server.runPeriodicUpdates()

	// Start the inactive room cleanup worker
	go server.runCleanupInactiveRooms()

	// Start the worker that passes on the role of game masters without a connection
	go server.runGameMasterChecks()

	// Note: Per-room tick loops are started when rooms are added via AddGameRoomAndStartTick

	return server
}

// HandleWebSocket handles incoming WebSocket connections. A connection for a room that a
// peer holds, named by the query parameter roomId, is passed on to that peer.
func (s *Server) HandleWebSocket(w http.ResponseWriter, r *http.Request) {
	if roomID := r.URL.Query().Get("roomId"); roomID != "" && websocket.IsWebSocketUpgrade(r) {
		if _, exists := s.roomManager.GetGameRoom(roomID); !exists && s.passOn(w, r, nil, roomKeyID, roomID) {
			return
		}
	}

	// Upgrade HTTP connection to WebSocket
	ws, err := upgrader.Upgrade(w, r, nil)
	if err != nil {
		log.Printf("Error upgrading connection: %v", err)
		return
	}

	// Create new connection
	connID := uuid.New().String()
	conn := &Connection{
		ID:         connID,
		connection: ws,
		client:     s.limits.clientOf(r),
	}

	// Handle connection
	go s.handleConnection(conn)
}

// handleConnection processes messages from a WebSocket connection
func (s *Server) handleConnection(conn *Connection) {
	defer func() {
		// Handle unexpected disconnection
		s.handleDisconnect(conn)
	}()

	for {
		// Read message from WebSocket
		var msg types.Message
		err := conn.connection.ReadJSON(&msg)
		if err != nil {
			// Check if this is a normal closure
			if websocket.IsCloseError(err, websocket.CloseNormalClosure, websocket.CloseGoingAway) {
				// Don't log every normal closure, it clutters the logs
				if conn.RoomID != "" {
					log.Printf("Connection %s closed normally from room %s", conn.ID, conn.RoomID)
				}
			} else {
				log.Printf("Error reading message: %v", err)
			}
			break
		}

		// Process message based on type
		switch msg.Type {
		case "RejoinGame":
			var req types.RejoinGameRequest
			if err := json.Unmarshal(msg.Payload, &req); err != nil {
				log.Printf("Error unmarshalling RejoinGame payload: %v", err)
				continue
			}
			s.handleRejoinGame(conn, req)

		case "Key":
			var req types.KeyStatusRequest
			if err := json.Unmarshal(msg.Payload, &req); err != nil {
				log.Printf("Error unmarshalling KeyStatus payload: %v", err)
				continue
			}
			s.handleKeyStatus(conn, req)

		case "ClientState":
			var req types.ClientStateRequest
			if err := json.Unmarshal(msg.Payload, &req); err != nil {
				log.Printf("Error unmarshalling ClientState payload: %v", err)
				continue
			}
			s.handleClientState(conn, req)

		case "Click":
			var req types.PlayerClickRequest
			if err := json.Unmarshal(msg.Payload, &req); err != nil {
				log.Printf("Error unmarshalling ClickStatus payload: %v", err)
				continue
			}
			s.handlePlayerClick(conn, req)

		case "SwitchTeam":
			s.handleSwitchTeam(conn)

		case "SetSpectator":
			var req types.SetSpectatorRequest
			if err := json.Unmarshal(msg.Payload, &req); err != nil {
				log.Printf("Error unmarshalling SetSpectator payload: %v", err)
				continue
			}
			s.handleSetSpectator(conn, req)

		case "ItemVote":
			var req types.ItemVoteRequest
			if err := json.Unmarshal(msg.Payload, &req); err != nil {
				log.Printf("Error unmarshalling ItemVote payload: %v", err)
				continue
			}
			s.handleItemVote(conn, req)

		case "ExitGame":
			var req types.ExitGameRequest
			if err := json.Unmarshal(msg.Payload, &req); err != nil {
				log.Printf("Error unmarshalling ExitGame payload: %v", err)
				continue
			}
			s.handleExitGame(conn, req)

		default:
			log.Printf("Unknown message type: %s", msg.Type)
		}
	}
}

// handleDisconnect handles unexpected disconnections
func (s *Server) handleDisconnect(conn *Connection) {
	// If connection is not associated with a room, nothing to do
	if conn.RoomID == "" {
		return
	}

	log.Printf("Handling disconnect for connection %s from room %s", conn.ID, conn.RoomID)

	s.serverLock.Lock()
	s.recordActivityLocked(conn.RoomID, conn.isBot)
	delete(s.connectionsByRoom[conn.RoomID], conn.ID)
	playerConnected := false
	for _, other := range s.connectionsByRoom[conn.RoomID] {
		playerConnected = playerConnected || other.PlayerID == conn.PlayerID
	}
	gameMasterChanged := s.syncConnectedPlayersLocked(conn.RoomID)
	s.serverLock.Unlock()
	if gameMasterChanged {
		s.queueFullUpdate(conn.RoomID)
	}

	if room, exists := s.roomManager.GetGameRoom(conn.RoomID); exists && !playerConnected {
		if conn.isBot {
			// A bot player never rejoins, so it would only hold a place
			s.removeBotPlayer(room, conn.PlayerID)
		} else {
			// The key releases can no longer arrive. A player that has already rejoined on
			// another connection started over there, and keeps the keys it pressed since.
			s.releaseHeldKeys(room, conn.PlayerID)
		}
	}

	s.spectatorUpdateQueue <- SpectatorUpdateQueueItem{RoomID: conn.RoomID}
}

// removeBotPlayer removes a bot player from a room and shows that to the others.
func (s *Server) removeBotPlayer(room *GameRoom, playerID string) {
	room.RemovePlayer(playerID)
	s.gameStateUpdateQueue <- GameUpdateQueueItem{RoomID: room.ID, Update: &types.GameUpdate{FullUpdate: true}}
	log.Printf("Removed bot player %s, which has no connection, from room %s", playerID, room.ID)
}

// syncConnectedPlayersLocked tells a room which of its players have a connection, from the
// connections the server holds for it, and reports whether its game master changed. Telling the
// room the whole set under serverLock keeps it in step with connectionsByRoom, also when a
// connection moves to another player. The caller must hold serverLock, which comes before the
// room's LockObject.
func (s *Server) syncConnectedPlayersLocked(roomID string) bool {
	room, exists := s.roomManager.GetGameRoom(roomID)
	if !exists {
		return false
	}
	connected := make(map[string]bool)
	for _, conn := range s.connectionsByRoom[roomID] {
		connected[conn.PlayerID] = true
	}
	return room.setConnectedPlayers(connected)
}

// queueFullUpdate asks for a full update of a room, read when it is sent.
func (s *Server) queueFullUpdate(roomID string) {
	s.gameStateUpdateQueue <- GameUpdateQueueItem{RoomID: roomID, Update: &types.GameUpdate{FullUpdate: true}}
}

// runGameMasterChecks passes on, once a second, the role of each game master that has been
// without a connection for GameMasterTimeout.
func (s *Server) runGameMasterChecks() {
	for {
		time.Sleep(GameMasterCheckInterval)
		s.checkGameMasters()
	}
}

// checkGameMasters passes on the role of each game master that has been without a connection for
// GameMasterTimeout, if there is a candidate, and shows the change to the room.
func (s *Server) checkGameMasters() {
	for _, roomID := range s.roomManager.GetGameRoomIDs() {
		room, exists := s.roomManager.GetGameRoom(roomID)
		if exists && room.updateGameMaster() {
			s.queueFullUpdate(roomID)
		}
	}
}

// recordActivityLocked records that something happened in a room, which keeps the cleanup from
// removing it, unless a bot player did it: only people keep a room alive. Any activity of a
// person counts as the person being there, for isUnattendedLocked too. The caller must hold
// serverLock.
func (s *Server) recordActivityLocked(roomID string, byBot bool) {
	if !byBot {
		now := time.Now()
		s.lastActivity[roomID] = now
		s.lastPersonConnected[roomID] = now
	}
}

// forgetRoomLocked drops what the server records per room, for a room it removed. The caller
// must hold serverLock.
func (s *Server) forgetRoomLocked(roomID string) {
	delete(s.lastActivity, roomID)
	delete(s.lastPersonConnected, roomID)
}

// hasConnectedPersonLocked reports whether a person, player or spectator, has a connection to a
// room. The caller must hold serverLock.
func (s *Server) hasConnectedPersonLocked(roomID string) bool {
	for _, conn := range s.connectionsByRoom[roomID] {
		if !conn.isBot {
			return true
		}
	}
	return false
}

// isInactiveLocked reports whether a room has been without activity for too long: for
// ROOM_CONNECTED_INACTIVE_TIMEOUT while a person is connected, and otherwise, as always in a
// training or stepped room, for ROOM_INACTIVE_TIMEOUT. The caller must hold serverLock.
func (s *Server) isInactiveLocked(room *GameRoom, now time.Time) bool {
	timeout := ROOM_INACTIVE_TIMEOUT
	if !room.IsTrainingMode() && !room.IsStepped() && s.hasConnectedPersonLocked(room.ID) {
		timeout = ROOM_CONNECTED_INACTIVE_TIMEOUT
	}
	return now.Sub(s.lastActivity[room.ID]) > timeout
}

// isUnattendedLocked reports whether a room has had no connection of a person for
// ROOM_UNATTENDED_TIMEOUT, and records the time if it has one now. A training room or a stepped
// room is never unattended: its client may drive it over HTTP alone. The caller must hold
// serverLock.
func (s *Server) isUnattendedLocked(room *GameRoom, now time.Time) bool {
	if room.IsTrainingMode() || room.IsStepped() {
		return false
	}
	if s.hasConnectedPersonLocked(room.ID) {
		s.lastPersonConnected[room.ID] = now
		return false
	}
	last, seen := s.lastPersonConnected[room.ID]
	if !seen {
		s.lastPersonConnected[room.ID] = now
		return false
	}
	return now.Sub(last) > ROOM_UNATTENDED_TIMEOUT
}

// runProcessGameUpdateQueue processes the game update queue
func (s *Server) runProcessGameUpdateQueue() {
	for {
		s.processGameUpdateQueue()
	}
}

func (s *Server) processGameUpdateQueue() {
	update := <-s.gameStateUpdateQueue
	go func() {
		_ = s.sendGameUpdate(update)
	}()
}

// sendGameUpdate sends the game state update to all connections to the room, to each as its
// player may see it
func (s *Server) sendGameUpdate(update GameUpdateQueueItem) error {
	room, exists := s.roomManager.GetGameRoom(update.RoomID)
	if !exists {
		return nil
	}

	// Collect connections, each with its player: a rejoin can change that meanwhile
	type recipient struct {
		conn     *Connection
		playerID string
	}
	s.serverLock.Lock()
	recipients := make([]recipient, 0)
	for _, conn := range s.connectionsByRoom[update.RoomID] {
		recipients = append(recipients, recipient{conn: conn, playerID: conn.PlayerID})
	}
	s.serverLock.Unlock()
	if len(recipients) == 0 {
		return nil
	}

	// Read the states now if this only asks for a full update; others carry their own
	updateMessage := update.Update
	if update.Update.FullUpdate && update.Update.Seq == 0 {
		updateMessage = fullUpdate(room)
	}

	// If this is a training game with accelerated tick rate, check if we should throttle spectator updates
	shouldThrottle := room.ShouldThrottleSpectatorUpdate()

	// Recipients with the same view share its payload
	payloads := make(map[*types.GameUpdate]json.RawMessage)
	othersView := updateMessage.For("")
	for _, to := range recipients {
		isSpectator := room.isSpectator(to.playerID)
		// For training games, skip this update for spectators due to throttling, to
		// maintain a viewable frame rate
		if shouldThrottle && isSpectator {
			continue
		}

		view := viewOf(updateMessage, othersView, to.playerID, isSpectator)
		payload, isMarshalled := payloads[view]
		if !isMarshalled {
			var err error
			if payload, err = json.Marshal(view); err != nil {
				// Marshalling fails on a state with a NaN, a known issue. Drop such an update
				log.Printf("sendGameUpdate:Error marshalling GameState: %v. %v", err, view)
				return nil
			}
			payloads[view] = payload
		}

		go func() {
			// Ignore write errors - connections may have been closed
			_ = s.writeToRoomConnection(update.RoomID, to.conn, types.Message{Type: "GameState", Payload: payload})
		}()
	}

	return nil
}

// viewOf returns what a recipient gets of an update: a spectator the truth, a cloaked player the
// truth about itself, and everybody else othersView, which is the update for a player that is not
// cloaked. All three are the update itself while nobody is cloaked.
func viewOf(update, othersView *types.GameUpdate, playerID string, isSpectator bool) *types.GameUpdate {
	if isSpectator {
		return update
	}
	if _, isCloaked := update.Cloaked[playerID]; isCloaked {
		return update.For(playerID)
	}
	return othersView
}

// writeToRoomConnection writes a message about a room to one of its connections. Callers
// run it on a goroutine per connection, so that a connection that stopped reading holds
// up nobody but itself, until writeLocked closes it. It drops the message if the
// connection has left the room since: a client that went on to another room must not see
// updates of the old one after the RejoinGameResponse, which waits for WriteMutex too.
func (s *Server) writeToRoomConnection(roomID string, conn *Connection, message types.Message) error {
	// Lock the connection before writing to prevent concurrent writes
	conn.WriteMutex.Lock()
	defer conn.WriteMutex.Unlock()

	s.serverLock.Lock()
	_, inRoom := s.connectionsByRoom[roomID][conn.ID]
	s.serverLock.Unlock()
	if !inRoom {
		return nil
	}
	return conn.writeLocked(message)
}

func (s *Server) runProcessSpectatorUpdateQueue() {
	for {
		s.processSpectatorUpdateQueue()
	}
}

func (s *Server) processSpectatorUpdateQueue() {
	update := <-s.spectatorUpdateQueue
	go func() {
		_ = s.sendSpectatorUpdate(update)
	}()
}

func (s *Server) sendSpectatorUpdate(update SpectatorUpdateQueueItem) error {
	// Build the spectator update from the GameObject states
	room, exists := s.roomManager.GetGameRoom(update.RoomID)
	if !exists {
		return nil
	}

	// Sent also when it is empty, or the clients would keep showing the last spectator that left
	spectators, seq := room.nextSpectatorList()
	payload := types.SpectatorUpdate{
		Seq:        seq,
		Spectators: spectators,
	}

	// Send update to all connections in this room
	connectionsToUpdate := make([]*Connection, 0)
	s.serverLock.Lock()
	for _, conn := range s.connectionsByRoom[update.RoomID] {
		connectionsToUpdate = append(connectionsToUpdate, conn)
	}
	s.serverLock.Unlock()

	message := types.Message{Type: "Spectators", Payload: util.Must(json.Marshal(payload))}
	for _, conn := range connectionsToUpdate {
		go func() {
			if err := s.writeToRoomConnection(update.RoomID, conn, message); err != nil {
				log.Printf("sendSpectatorUpdate:Error sending Spectators to connection %s: %v. %v", conn.ID, err, spectators)
			}
		}()
	}

	return nil
}

// runPeriodicUpdates ensures that all rooms get updated occasionally
func (s *Server) runPeriodicUpdates() {
	for {
		time.Sleep(FULL_UPDATE_INTERVAL)
		s.triggerPeriodicUpdates()
	}
}

// triggerPeriodicUpdates triggers updates for all rooms
func (s *Server) triggerPeriodicUpdates() {

	// Send full updates to all rooms
	roomIDs := s.roomManager.GetGameRoomIDs()
	for _, roomID := range roomIDs {
		s.gameStateUpdateQueue <- GameUpdateQueueItem{
			RoomID: roomID,
			Update: &types.GameUpdate{FullUpdate: true},
		}
	}
}

// runCleanupInactiveRooms ensures that inactive rooms are cleaned up
func (s *Server) runCleanupInactiveRooms() {
	for {
		time.Sleep(ROOM_CLEANUP_INTERVAL)
		s.cleanupInactiveRooms()
	}
}

// cleanupInactiveRooms removes the rooms that are inactive, have no people in them, or have
// had no person connected for a while, and in the other rooms the bot players that never
// connected
func (s *Server) cleanupInactiveRooms() {
	s.removeInactiveRooms()
	s.removeUnconnectedBots()
}

// removeInactiveRooms removes the rooms that are inactive, have no people in them, or have had
// no person connected for ROOM_UNATTENDED_TIMEOUT. A person who closed the page stays a player
// of the room, so without the last check an abandoned room, and the bots playing in it, would
// stay until it is inactive.
func (s *Server) removeInactiveRooms() {
	roomIDs := s.roomManager.GetGameRoomIDs()

	s.serverLock.Lock()
	defer s.serverLock.Unlock()

	now := time.Now()
	for _, roomID := range roomIDs {
		room, exists := s.roomManager.GetGameRoom(roomID)
		if !exists {
			continue
		}
		var reason string
		switch {
		case s.isInactiveLocked(room, now):
			reason = removedInactive
		case !room.hasPeople():
			reason = removedEmpty
		case s.isUnattendedLocked(room, now):
			reason = removedUnattended
		default:
			continue
		}
		s.roomManager.RemoveGameRoom(roomID)
		s.forgetRoomLocked(roomID)
		s.siem.roomRemoved(room, reason)
		log.Printf("Removed game room %s: %s", roomID, reason)
	}
}

// removeUnconnectedBots removes the bot players that have no connection BOT_CONNECT_TIMEOUT
// after they joined. A bot joins before it connects, so one that never did has no connection to
// lose.
func (s *Server) removeUnconnectedBots() {
	for _, roomID := range s.roomManager.GetGameRoomIDs() {
		room, exists := s.roomManager.GetGameRoom(roomID)
		if !exists {
			continue
		}
		botIDs := room.botsJoinedBefore(time.Now().Add(-BOT_CONNECT_TIMEOUT))
		if len(botIDs) == 0 {
			continue
		}
		connected := make(map[string]bool)
		s.serverLock.Lock()
		for _, conn := range s.connectionsByRoom[roomID] {
			connected[conn.PlayerID] = true
		}
		s.serverLock.Unlock()
		// Removing a player waits for the simulation lock, so never while holding serverLock
		for _, botID := range botIDs {
			if !connected[botID] {
				s.removeBotPlayer(room, botID)
			}
		}
	}
}

// addRoomWithFreeCode adds a new room under a code that no other room has, on this server or, as
// far as the peers can be asked, on theirs. It starts the room's tick loop, unless it is a
// stepped one. It returns errNoFreeRoomCode if every code it drew was taken, and otherwise the
// errors of AddGameRoomBelowLimit, whose onAdd this is.
func (s *Server) addRoomWithFreeCode(ctx context.Context, room *GameRoom, onAdd func()) error {
	askPeers := s.peers != nil
	for range maxRoomCodeDraws {
		// Nobody else has the room yet, so its code can still change
		room.RoomCode = s.newRoomCode()
		if askPeers {
			owner, err := s.peers.findOwner(ctx, roomKeyCode, room.RoomCode)
			if err != nil {
				// A room whose code may be taken is better than none while a pod restarts
				log.Printf("Could not ask the peers for the code of new room %s, so only this server's are checked: %v", room.ID, err)
				askPeers = false
			} else if owner != "" {
				continue
			}
		}

		var err error
		if room.IsStepped() {
			// A stepped room has no tick loop; it advances only when stepped
			err = s.roomManager.AddGameRoomBelowLimit(room, MaxSteppedRooms, onAdd)
		} else {
			err = s.AddGameRoomAndStartTick(room, onAdd)
		}
		if !errors.Is(err, errRoomCodeTaken) {
			return err
		}
	}
	return errNoFreeRoomCode
}

// AddGameRoomAndStartTick adds a room to the room manager and starts its tick loop, unless
// AddGameRoomBelowLimit refuses it, whose onAdd and errors these are.
// Each tick runs on its own goroutine. Ticks that fall behind wait for the room's
// simulation lock and run one after another, each up to the sim clock's time by then.
func (s *Server) AddGameRoomAndStartTick(room *GameRoom, onAdd func()) error {
	maxRooms := MaxRooms
	if s.trainingStepAPIEnabled {
		maxRooms = math.MaxInt
	}
	if err := s.roomManager.AddGameRoomBelowLimit(room, maxRooms, onAdd); err != nil {
		return err
	}
	room.StartTickLoop(func(r *GameRoom, event *game_objects.GameEvent) {
		go s.processEvent(r, event)
	})
	return nil
}

// GetRoom returns a game room by ID. This is primarily intended for testing.
func (s *Server) GetRoom(roomID string) (*GameRoom, bool) {
	return s.roomManager.GetGameRoom(roomID)
}
