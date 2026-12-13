package game_objects

// heldKeys says which of the movement keys a player holds down.
type heldKeys struct {
	up, left, down, right bool
	// rightLast says that, of A and D, D was pressed last
	rightLast bool
}

// set records a press or release of key. It ignores every key but W, A, S and D.
// A repeated press of a held key does not make it the one pressed last.
func (k *heldKeys) set(key string, isDown bool) {
	switch key {
	case "W":
		k.up = isDown
	case "A":
		if isDown && !k.left {
			k.rightLast = false
		}
		k.left = isDown
	case "S":
		k.down = isDown
	case "D":
		if isDown && !k.right {
			k.rightLast = true
		}
		k.right = isDown
	}
}

// directionX returns the horizontal direction the held keys steer in: -1 for left,
// 1 for right and 0 for neither. With both A and D held, the one pressed last wins.
func (k *heldKeys) directionX() float64 {
	switch {
	case k.right && (!k.left || k.rightLast):
		return 1
	case k.left:
		return -1
	default:
		return 0
	}
}

// directionY returns the vertical direction the held keys point in: -1 for up, 1 for
// down and 0 for neither or both.
func (k *heldKeys) directionY() float64 {
	switch {
	case k.up && !k.down:
		return -1
	case k.down && !k.up:
		return 1
	default:
		return 0
	}
}
