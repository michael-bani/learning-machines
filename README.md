# Learning machines

Three small neural networks that train in the browser, written in plain JavaScript.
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

## Cars (`cars.html`)

Each car has its own network with 74 parameters: 6 inputs, 8 tanh units, 2 outputs.

- **Inputs:** five distances to the edge of the road, and speed.
- **Outputs:** steering and throttle.
- **Training:** no backpropagation. In each generation of 50 cars, the best 4 are kept,
  4 are random, and the rest come from crossover and mutation of good ones.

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
