package server

import (
	"encoding/json"
	"errors"
	"net/http"
	"strings"

	"go-ws-server/pkg/server/game_objects"
	"go-ws-server/pkg/server/types"
)

// The last segments of the paths of the endpoints of the game master under /api/rooms/{id}.
const (
	settingsPathSuffix = "/settings"
	pausePathSuffix    = "/pause"
	resumePathSuffix   = "/resume"
	// teamPathSuffix ends /api/rooms/{id}/players/{playerId}/team
	teamPathSuffix = "/team"
)

// maxSettingsBodyBytes is the largest body of a change of settings that is read.
const maxSettingsBodyBytes = 1 << 20

// RoomActionHTTPResponse is the response of a request of the game master: a change of settings,
// a pause or a resume.
type RoomActionHTTPResponse struct {
	Success bool   `json:"success"`
	Error   string `json:"error,omitempty"`
}

// writeRoomAction writes a response of a request of the game master.
func writeRoomAction(w http.ResponseWriter, status int, message string) {
	w.WriteHeader(status)
	writeJSON(w, RoomActionHTTPResponse{Success: status == http.StatusOK, Error: message})
}

// extractRoomActionPathParams extracts roomId from /api/rooms/{roomId}<suffix>.
func extractRoomActionPathParams(path, suffix string) (roomID string, ok bool) {
	const prefix = "/api/rooms/"
	if !strings.HasPrefix(path, prefix) || !strings.HasSuffix(path, suffix) {
		return "", false
	}
	roomID = strings.TrimSuffix(strings.TrimPrefix(path, prefix), suffix)
	return roomID, roomID != "" && !strings.Contains(roomID, "/")
}

// gameMasterRequest does the checks that every request of the game master starts with, in the
// order of HandleAddBot, and answers the request itself when one fails: the method, the token
// (401), the room (404, after passing the request on to the pod that holds it), a token of
// nobody in the room (403) and of a player that is not the game master (403), and then a
// training room (409 with trainingRefusal). The refusals for the token are denied accesses for
// operation. It returns the room and the game master, or false when it has answered.
func (s *Server) gameMasterRequest(w http.ResponseWriter, r *http.Request, method, suffix string, operation deniedOperation, trainingRefusal roomConflict) (*GameRoom, *ConnectedPlayer, bool) {
	roomID, pathOK := extractRoomActionPathParams(r.URL.Path, suffix)
	room, player, ok := s.gameMasterRequestFor(w, r, method, roomID, pathOK, "/api/rooms/{roomId}"+suffix, operation)
	if !ok {
		return nil, nil, false
	}
	if room.IsTrainingMode() {
		writeRoomAction(w, http.StatusConflict, trainingRefusal.Error())
		return nil, nil, false
	}
	return room, player, true
}

// gameMasterRequestFor is gameMasterRequest without the check of a training room, for a path
// that the caller has parsed: roomID is its room, pathOK whether it has the form format.
func (s *Server) gameMasterRequestFor(w http.ResponseWriter, r *http.Request, method, roomID string, pathOK bool, format string, operation deniedOperation) (*GameRoom, *ConnectedPlayer, bool) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Access-Control-Allow-Origin", "*")
	w.Header().Set("Access-Control-Allow-Methods", method+", OPTIONS")
	w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Player-Token")
	if r.Method == http.MethodOptions {
		w.WriteHeader(http.StatusOK)
		return nil, nil, false
	}
	if r.Method != method {
		writeRoomAction(w, http.StatusMethodNotAllowed, "Method not allowed")
		return nil, nil, false
	}
	if !pathOK {
		writeRoomAction(w, http.StatusBadRequest, "Invalid URL format. Expected: "+format)
		return nil, nil, false
	}

	playerToken := playerTokenFromHeaders(r)
	if playerToken == "" {
		s.reportMissingToken(r, operation, roomID)
		writeRoomAction(w, http.StatusUnauthorized, "Player token is required (provide via X-Player-Token header or Authorization: Bearer header)")
		return nil, nil, false
	}
	room, exists := s.roomManager.GetGameRoom(roomID)
	if !exists {
		if s.passOn(w, r, nil, roomKeyID, roomID) {
			return nil, nil, false
		}
		writeRoomAction(w, http.StatusNotFound, "Room not found")
		return nil, nil, false
	}
	player, isGameMaster := room.gameMasterByToken(playerToken)
	if player == nil {
		s.reportDenied(s.limits.clientOf(r), operation, deniedInvalidToken, room)
		writeRoomAction(w, http.StatusForbidden, "Player token is not authorized for this room")
		return nil, nil, false
	}
	if !isGameMaster {
		s.reportDenied(s.limits.clientOf(r), operation, deniedNotGameMaster, room)
		writeRoomAction(w, http.StatusForbidden, notGameMasterMessage)
		return nil, nil, false
	}
	return room, player, true
}

// answerRoomAction answers a request of the game master that the room has carried out, or
// refused with err. A refusal because the role has passed meanwhile is a denied access, as it
// would have been a moment later. What the room did is shown to it at once.
func (s *Server) answerRoomAction(w http.ResponseWriter, r *http.Request, room *GameRoom, player *ConnectedPlayer, operation deniedOperation, changed bool, err error) {
	var conflict roomConflict
	switch {
	case errors.Is(err, errNotGameMaster):
		s.reportDenied(s.limits.clientOf(r), operation, deniedNotGameMaster, room)
		writeRoomAction(w, http.StatusForbidden, notGameMasterMessage)
		return
	case errors.As(err, &conflict):
		writeRoomAction(w, http.StatusConflict, conflict.Error())
		return
	case err != nil:
		writeRoomAction(w, http.StatusInternalServerError, err.Error())
		return
	}
	s.serverLock.Lock()
	s.recordActivityLocked(room.ID, player.IsBot)
	s.serverLock.Unlock()
	if changed {
		s.queueFullUpdate(room.ID)
	}
	writeRoomAction(w, http.StatusOK, "")
}

// changeSettingsHTTPRequest is the body of a change of settings. RoomName tells a name left out,
// which keeps the room's, from an empty one, which is refused; it hides that of the settings.
type changeSettingsHTTPRequest struct {
	types.RoomSettings
	RoomName *string `json:"roomName"`
}

// HandleChangeSettings handles PUT /api/rooms/{roomId}/settings: the game master changes the
// room's settings. The body is the whole settings, as settings in a full update writes them, and
// is checked as POST /api/createGame checks them; without roomName the room keeps its name. An
// accepted change is in effect at once, or during a round of a match waits for the next round (see
// changeSettings), and sends a full update; one that changes nothing sends nothing.
func (s *Server) HandleChangeSettings(w http.ResponseWriter, r *http.Request) {
	room, player, ok := s.gameMasterRequest(w, r, http.MethodPut, settingsPathSuffix, deniedChangeSettings, errNoSettings)
	if !ok {
		return
	}
	r.Body = http.MaxBytesReader(w, r.Body, maxSettingsBodyBytes)
	var req changeSettingsHTTPRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeRoomAction(w, http.StatusBadRequest, "Invalid request format")
		return
	}
	settings := req.RoomSettings
	if req.RoomName != nil {
		if err := validateRoomName(*req.RoomName); err != nil {
			writeRoomAction(w, http.StatusBadRequest, err.Error())
			return
		}
		settings.RoomName = *req.RoomName
	}
	if err := room.validateSettings(&settings); err != nil {
		writeRoomAction(w, http.StatusBadRequest, err.Error())
		return
	}
	changed, err := room.changeSettings(player.ID, normalizeSettings(&settings))
	var invalid invalidSettings
	if errors.As(err, &invalid) {
		writeRoomAction(w, http.StatusBadRequest, invalid.Error())
		return
	}
	s.answerRoomAction(w, r, room, player, deniedChangeSettings, changed, err)
}

// HandlePauseMatch handles POST /api/rooms/{roomId}/pause: the game master holds a match room
// that is in match_over in paused, so that it can change the settings before the next match.
func (s *Server) HandlePauseMatch(w http.ResponseWriter, r *http.Request) {
	room, player, ok := s.gameMasterRequest(w, r, http.MethodPost, pausePathSuffix, deniedPause, errTrainingNoMatch)
	if !ok {
		return
	}
	err := room.pauseMatch(player.ID)
	s.answerRoomAction(w, r, room, player, deniedPause, err == nil, err)
}

// HandleResumeMatch handles POST /api/rooms/{roomId}/resume: the game master ends the pause,
// and the room goes on as at the end of match_over.
func (s *Server) HandleResumeMatch(w http.ResponseWriter, r *http.Request) {
	room, player, ok := s.gameMasterRequest(w, r, http.MethodPost, resumePathSuffix, deniedResume, errTrainingNoMatch)
	if !ok {
		return
	}
	err := room.resumeMatch(player.ID)
	s.answerRoomAction(w, r, room, player, deniedResume, err == nil, err)
}

// SetTeamHTTPRequest is the body of a move of a player to a team by the game master.
type SetTeamHTTPRequest struct {
	Team int `json:"team"`
}

// extractTeamPathParams extracts roomId and playerId from /api/rooms/{roomId}/players/{playerId}/team.
func extractTeamPathParams(path string) (roomID, playerID string, ok bool) {
	parts := strings.Split(path, "/")
	// parts = ["", "api", "rooms", "{roomId}", "players", "{playerId}", "team"]
	if len(parts) == 7 && parts[0] == "" && parts[1] == "api" && parts[2] == "rooms" && parts[4] == "players" && "/"+parts[6] == teamPathSuffix {
		return parts[3], parts[5], parts[3] != "" && parts[5] != ""
	}
	return "", "", false
}

// HandleSetPlayerTeam handles PUT /api/rooms/{roomId}/players/{playerId}/team: the game master
// puts a player, bot or person, on team 1 or 2 of a match room with teams, by the rules of a
// player's own switch (see setTeamLocked). After the checks of every request of the game master
// and of the body, the room checks the game master again, then the player (404 when it is not in
// the room, 400 for a spectator), the teams (409 without them), and the phase and the team left
// behind (409). A move to the team the player is on answers 200 and sends nothing; a move sends
// a full update.
func (s *Server) HandleSetPlayerTeam(w http.ResponseWriter, r *http.Request) {
	roomID, playerID, pathOK := extractTeamPathParams(r.URL.Path)
	room, master, ok := s.gameMasterRequestFor(w, r, http.MethodPut, roomID, pathOK, "/api/rooms/{roomId}/players/{playerId}"+teamPathSuffix, deniedSetTeam)
	if !ok {
		return
	}
	r.Body = http.MaxBytesReader(w, r.Body, maxSettingsBodyBytes)
	var req SetTeamHTTPRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeRoomAction(w, http.StatusBadRequest, "Invalid request format")
		return
	}
	if req.Team != game_objects.Team1 && req.Team != game_objects.Team2 {
		writeRoomAction(w, http.StatusBadRequest, "team must be 1 or 2")
		return
	}
	changed, err := room.movePlayerTeam(master.ID, playerID, req.Team)
	switch {
	case errors.Is(err, errPlayerNotInRoom):
		writeRoomAction(w, http.StatusNotFound, err.Error())
	case errors.Is(err, errSpectatorNoTeam):
		writeRoomAction(w, http.StatusBadRequest, err.Error())
	default:
		s.answerRoomAction(w, r, room, master, deniedSetTeam, changed, err)
	}
}
