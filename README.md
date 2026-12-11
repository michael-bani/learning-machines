# Learning machines

Six small networks that train in the browser, written in plain JavaScript.
Open `index.html` to choose one.

## Snake (`snake.html`)

A deep Q-network with 5,379 parameters: 17 inputs, 256 ReLU units, 3 outputs.

- **Inputs:** danger ahead, right and left (3); current heading (4); food direction (4);
  free squares before a wall or body piece in each of the three directions (3);
  share of the board still reachable after each move (3).
- **Outputs:** the estimated value of going straight, turning right or turning left.
- **Rewards:** +10 for food, -10 for dying or going too long without eating.
- **Training:** Adam, discount 0.9, batches of 64 from a replay memory, with a target network.

It does not see the shape of its body, so a long snake can still trap itself.

## Car (`cars.html`)

A deep Q-network with 5,513 parameters: 11 inputs, two layers of 64 ReLU units, 9 outputs.

- **Inputs:** five distances to the kerb, speed, direction to the route a short and a longer way ahead (4),
  distance left to the destination.
- **Outputs:** three steering choices times three pedals (accelerate, coast, brake). The car turns less at high speed.
- **Rewards:** progress along the route, +10 on arrival, -10 for leaving the road.
- **Route:** computed by shortest-path search, not learned. The network learns to drive it.

## Guitar chords (`guitar.html`)

A deep Q-network with 49,308 parameters: 98 inputs, two layers of 128 ReLU units, 156 outputs.

- **Inputs:** finger positions (13), chord notes (24), distance from each finger to each
  note (48), what each string sounds (12), hand position (1).
- **Outputs:** place a finger (120), lift one (4), barre (5), move the hand (12), strum (15).
  Moves that break the hand's limits are masked out.
- **Rewards:** feedback for notes gained or lost, +10 for a correct strum, -3 for a wrong one,
  and a small cost per move.
- **Training:** double DQN with replay memory. It starts with one finger and gets another
  after mastering five chords. A chord only counts if it uses its own number of fingers (1 to 4),
  each holding down a strummed string.

## Moon landing (`moon.html`)

A deep Q-network with 5,126 parameters: 8 inputs, two layers of 64 ReLU units, 6 outputs.

- **Inputs:** horizontal offset from the pad (coarse and fine), height, velocity (2, plus a clipped horizontal speed),
  tilt, whether it is resting on the ground.
- **Outputs:** nothing, engine, turn left, turn right, engine with either turn.
- **Rewards:** getting closer, slower and more upright; +10 for a soft landing on the pad, -6 for a crash.
- **Training:** double DQN with replay memory and a target network.

## 2048 (`2048.html`)

An n-tuple network: eight groups of four cells, each with its own table of 65,536 weights, also read on
the rotated and mirrored board. The value of a board is the sum of the entries it matches.

- **Moves:** the one with the highest immediate points plus value of the resulting board.
- **Training:** temporal difference learning. The saved brain was trained for about 160,000 games.

The game 2048 is by [Gabriele Cirulli](https://github.com/gabrielecirulli/2048) (MIT). The rules are reimplemented here.

## Four in a row (`four.html`)

An n-tuple network: 118 groups of cells (all lines of four, plus 2x3 and 3x2 blocks), 218,368 weights.
Each cell is empty, empty and playable, red or yellow. Positions are also read mirrored.

- **Moves:** alpha-beta search, 1 to 7 moves ahead, scored by the network.
- **Training:** temporal difference learning from games against itself. The saved brain played about 3.5 million.
