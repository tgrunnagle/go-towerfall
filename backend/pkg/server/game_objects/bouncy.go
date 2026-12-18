package game_objects

import (
	"math"
	"time"

	"go-ws-server/pkg/server/constants"
	"go-ws-server/pkg/server/geo"
)

const (
	// bounceGapPx is how far off a surface a bouncy arrow starts after it bounced.
	bounceGapPx = 1e-6
	// contactTolerancePx is the rounding error allowed in where an arrow meets a surface. It
	// is below bounceGapPx, so that an arrow does not meet the surface it just left.
	contactTolerancePx = 1e-9
	// surfaceProbePx is how far from a surface, and from its ends, to look for a block that
	// covers it.
	surfaceProbePx = 1e-3
)

// bouncyFlight is the state of a bouncy arrow while it is being moved.
type bouncyFlight struct {
	x, y, dx, dy float64
	bounces      int
	landed       bool
	legs         []flightLeg
}

// surfaceContact is where an arrow meets the surface of a block.
type surfaceContact struct {
	point *geo.Point
	// distance is how far the point is from the arrow's tail
	distance float64
	// normalX and normalY are the unit direction out of the block
	normalX, normalY float64
}

// isBouncy reports whether the arrow is a bouncy arrow that has not landed yet.
func (a *ArrowGameObject) isBouncy() bool {
	kind, _ := a.GetStateValue(constants.StateKind)
	return kind == constants.ItemKindBouncy
}

// bounces returns how often the arrow has bounced.
func (a *ArrowGameObject) bounces() int {
	bounces, exists := a.GetStateValue(constants.StateBounces)
	if !exists {
		return 0
	}
	return bounces.(int)
}

// canHit reports whether the arrow, where it is now, hits player. One that has not bounced
// spares the player that shot it, and one that a magnet dropped spares everybody. No arrow
// hits a teammate of its shooter (CanHarm), and so a teammate cannot catch it either.
func (a *ArrowGameObject) canHit(player *PlayerGameObject) bool {
	return !a.falling.Load() && (a.SourcePlayer != player || a.bounces() > 0) && CanHarm(a.shooter(), player)
}

// flyBouncy returns where a bouncy arrow is at now. It does not change the arrow.
//
// The arrow flies straight until its tip meets a block. Its tail then moves up to that
// point, so that the arrow points away from the surface, its velocity is mirrored there, and
// it flies on for the rest of the time. So at the end neither its tail nor its tip is in a
// block. When it has no bounce left it lands instead, as an ordinary arrow does, with its
// tail before the block. The velocity of a landed one is the one it landed with. Where the
// room's gravity changes on the way, the flight is split there as at a bounce.
func (a *ArrowGameObject) flyBouncy(now time.Time, roomObjects []GameObject) *bouncyFlight {
	const gravity = constants.AccelerationDueToGravityMetersPerSec2 * constants.PxPerMeter
	const maxSpeed = constants.ArrowMaxVelocityMetersPerSec * constants.PxPerMeter

	start := a.position()
	dx, _ := a.GetStateValue(constants.StateDx)
	dy, _ := a.GetStateValue(constants.StateDy)
	lastUpdate, _ := a.GetStateValue(constants.StateLastLocUpdateTime)
	f := &bouncyFlight{x: start.X, y: start.Y, dx: dx.(float64), dy: dy.(float64), bounces: a.bounces()}
	solids := solidPolygons(roomObjects)

	phases := a.roomEffects.gravityPhases(lastUpdate.(time.Time), now)
	for {
		// The time left in the current phase stays in phases[0] across bounces; a change of
		// the gravity moves on to the next phase
		phase := &phases[0]
		fromX, fromY := f.x, f.y
		move := math.Hypot(f.dx, f.dy) * phase.seconds
		contact := meetSurface(f.x, f.y, f.dx, f.dy, move+constants.ArrowLengthPx, solids)
		used := phase.seconds
		if contact != nil {
			used = 0
			if move > 0 {
				used = phase.seconds * math.Max(0, contact.distance-constants.ArrowLengthPx) / move
			}
		}
		f.x += f.dx * used
		f.y += f.dy * used
		f.dy = capVelocity(f.dy+gravity*phase.ratio*used, maxSpeed)
		phase.seconds -= used
		if contact == nil {
			// Gravity has turned the arrow, which can bring its tip into a block
			contact = meetSurface(f.x, f.y, f.dx, f.dy, constants.ArrowLengthPx, solids)
		}
		if contact == nil && len(phases) > 1 {
			// The gravity changes here
			f.addLeg(fromX, fromY)
			phases = phases[1:]
			continue
		}

		if contact == nil || f.bounces >= constants.BouncyArrowBounces {
			f.addLeg(fromX, fromY)
			f.landed = contact != nil
			return f
		}
		f.x, f.y = contact.point.X, contact.point.Y
		f.addLeg(fromX, fromY)
		f.bounce(contact)
	}
}

// addLeg records that the arrow flew straight from (fromX, fromY) to where it is.
func (f *bouncyFlight) addLeg(fromX, fromY float64) {
	f.legs = append(f.legs, flightLeg{
		line:    geo.NewLine(geo.NewPoint(fromX, fromY), geo.NewPoint(f.x, f.y)),
		bounced: f.bounces > 0,
	})
}

// bounce mirrors the arrow's velocity on the surface it is at.
func (f *bouncyFlight) bounce(c *surfaceContact) {
	f.x += c.normalX * bounceGapPx
	f.y += c.normalY * bounceGapPx
	// On a long tick gravity can have turned the arrow away from a ceiling already
	if into := f.dx*c.normalX + f.dy*c.normalY; into < 0 {
		f.dx -= 2 * into * c.normalX
		f.dy -= 2 * into * c.normalY
	}
	f.dx *= constants.BouncyArrowSpeedRatio
	f.dy *= constants.BouncyArrowSpeedRatio
	f.bounces++
}

// meetSurface returns the first surface of solids that a straight line from (x, y) in the
// direction (dirX, dirY) enters within reach, or nil if there is none.
func meetSurface(x, y, dirX, dirY, reach float64, solids []*geo.Polygon) *surfaceContact {
	length := math.Hypot(dirX, dirY)
	if length == 0 {
		return nil
	}
	dirX, dirY = dirX/length, dirY/length

	var first *surfaceContact
	for _, solid := range solids {
		outwards := 1.0
		if signedArea(solid) < 0 {
			outwards = -1
		}
		for _, side := range solid.GetLines() {
			alongX, alongY := side.B.X-side.A.X, side.B.Y-side.A.Y
			sideLength := math.Hypot(alongX, alongY)
			if sideLength == 0 {
				continue
			}
			alongX, alongY = alongX/sideLength, alongY/sideLength
			normalX, normalY := outwards*alongY, -outwards*alongX
			// How fast the line nears the surface. It leaves the block on the other sides
			nearing := -(dirX*normalX + dirY*normalY)
			if nearing <= contactTolerancePx {
				continue
			}
			distance := ((x-side.A.X)*normalX + (y-side.A.Y)*normalY) / nearing
			if distance < -contactTolerancePx || distance > reach {
				continue
			}
			distance = math.Max(0, distance)
			if first != nil && distance >= first.distance {
				continue
			}
			point := geo.NewPoint(x+distance*dirX, y+distance*dirY)
			at := (point.X-side.A.X)*alongX + (point.Y-side.A.Y)*alongY
			if at < -contactTolerancePx || at > sideLength+contactTolerancePx {
				continue
			}
			// Blocks that lie against each other hide the sides between them. A line that
			// meets a floor just where two blocks join must not bounce off such a side
			at = math.Max(surfaceProbePx, math.Min(at, sideLength-surfaceProbePx))
			if insideAny(geo.NewPoint(
				side.A.X+at*alongX+surfaceProbePx*normalX,
				side.A.Y+at*alongY+surfaceProbePx*normalY,
			), solids) {
				continue
			}
			first = &surfaceContact{point: point, distance: distance, normalX: normalX, normalY: normalY}
		}
	}
	return first
}

// signedArea returns twice the area of a polygon, above 0 if its points go clockwise on
// the screen, where y points down.
func signedArea(polygon *geo.Polygon) float64 {
	area := 0.0
	for _, side := range polygon.GetLines() {
		area += side.A.X*side.B.Y - side.B.X*side.A.Y
	}
	return area
}

// insideAny reports whether point lies inside any of solids.
func insideAny(point *geo.Point, solids []*geo.Polygon) bool {
	for _, solid := range solids {
		if solid.Contains(point) {
			return true
		}
	}
	return false
}
