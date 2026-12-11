# Learning machines

Small neural networks that learn to play games in the browser, written in plain JavaScript
with no libraries and no build step.

**Live:** https://michael-bani.github.io/learning-machines/

Every demo can learn from zero while you watch, or load a saved network.

## Layout

```
index.html        home page
style.css
snake/            one folder per demo:
car/                index.html  page
guitar/             style.css   styles
moon/               main.js     game, network and interface
2048/               brain.js    saved weights
four/
```

To run it locally, start a web server in this folder (`python3 -m http.server`) and open
http://localhost:8000.

## Deep Q-networks

All three use replay memory and a target network, and are trained with Adam.

### Snake (`snake/`)

17 inputs, 256 ReLU units, 3 outputs (5,379 weights).

- **Inputs:** danger ahead, right and left; heading (4); food direction (4); free squares in each of the
  three directions; share of the board still reachable after each move.
- **Outputs:** go straight, turn right, turn left.
- **Rewards:** +10 for food, -10 for dying or going too long without eating. Adjustable.

You can also race the saved network. The snake does not see the shape of its body, so a long one can still
trap itself.

### Self-driving car (`car/`)

11 inputs, two layers of 64 units, 9 outputs (5,513 weights). Tap the map to set the destination.

- **Inputs:** five distances to the kerb, speed, direction to two points ahead on the route (4),
  distance left.
- **Outputs:** three steering choices times three pedals. The car turns less at high speed.
- **Rewards:** progress along the route, arriving, leaving the road, a cost per move. Adjustable.
  There is also a small penalty for driving close to the kerb.
- **Route:** found by shortest-path search, not learned. It can be switched off.

### Guitar chords (`guitar/`)

98 inputs, two layers of 128 units, 156 outputs (49,308 weights). Double DQN.

- **Inputs:** fingers (13), chord notes (24), distance from each finger to each note (48),
  what each string sounds (12), hand position (1).
- **Outputs:** place a finger (120), lift one (4), barre (5), move the hand (12), strum (15).
  Moves beyond the hand's limits are masked out.
- **Rewards:** notes gained or lost, +10 for a correct strum, -3 for a wrong one, a small cost per move.
- **Levels:** 20 chords. A chord counts only if it uses its own number of fingers (1 to 4), each holding
  down a strummed string. Mastering five unlocks the next finger.

## PPO (proximal policy optimization)

### Moon landing (`moon/`)

An actor (8 inputs, two layers of 64 tanh units, 6 action probabilities) and a critic of the same shape
with 1 output. The algorithm is in `moon/ppo.js`. Tap to move the pad.

- **Inputs:** offset from the pad (2), height, horizontal speed (2), vertical speed, tilt,
  resting on the ground.
- **Outputs:** nothing, engine, turn left, turn right, engine with either turn.
- **Rewards:** getting closer, slower and more upright; landing, crashing, engine use. Adjustable.
- **Training:** 2,048 decisions per round, advantages by GAE (discount 0.99, lambda 0.95),
  then 6 passes in batches of 64 with the probability ratio clipped at 0.2.

## N-tuple networks

An n-tuple network has no hidden layers. It looks at fixed groups of cells, keeps one table of weights per
group, and adds up the entries that match the current board. Both are trained by temporal difference learning.

### 2048 (`2048/`)

Eight groups of four cells, each with 65,536 weights, also read on the rotated and mirrored board.
It picks the move with the highest immediate points plus value of the resulting board.
The saved network was trained for about 160,000 games. You can play yourself and see its suggestion.

2048 is by [Gabriele Cirulli](https://github.com/gabrielecirulli/2048) (MIT). The rules are reimplemented here.

### Four in a row (`four/`)

118 groups of cells (all lines of four, plus 2x3 and 3x2 blocks), 218,368 weights, also read mirrored.
Each cell is empty, empty and playable, red or yellow.

- **Moves:** alpha-beta search 1, 3 or 7 moves ahead, scored by the network.
- **Training:** games against itself. The saved network played about 3.5 million.
