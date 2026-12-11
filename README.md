# Learning machines

Small neural networks that learn to play games in the browser, written in plain JavaScript
with no build step. Only the robot arm uses a library, the MuJoCo physics engine.

**Live:** https://michael-bani.github.io/learning-machines/

Every demo except the robot arm can learn from zero while you watch, or load a saved network.

## Layout

```
index.html        home page
style.css
snake/            one folder per demo:
car/                index.html  page
moon/               style.css   styles
2048/               main.js     game, network and interface
four/               brain.js    saved weights
fox/
creature/
                    ppo.js      training algorithm (moon only)
arm/                also the MuJoCo model, and training/ in Python
train/              Python training for the other demos
```

To run it locally, start a web server in this folder (`python3 -m http.server`) and open
http://localhost:8000.

## Training in Python

`train/` has the games and training algorithms of the demos rewritten in Python: PyTorch for DQN and PPO,
numba for the n-tuple networks, plain Python for NEAT. The robot arm has its own in `arm/training/`.

```
pip install -r train/requirements.txt
python train/snake.py                          # train and evaluate
python train/snake.py --eval snake/brain.js    # evaluate the saved weights
python train/snake.py --out snake/brain.js     # train and replace them
```

Results of training from zero on two CPU cores:

| Script | Method | Result | Test |
|---|---|---|---|
| `snake.py` | DQN | 65 food on average, 100 at most | 200 games |
| `car.py` | double DQN | 99% arrive | 500 trips |
| `moon.py` | PPO | 99% land | 1,000 flights |
| `fox.py` | NEAT | reaches the 20,000 frame limit | 20 courses |
| `game2048.py` | n-tuple, TD(0) | 94% reach 2048 | 1,000 games |
| `four.py --games 800000` | n-tuple, self-play | wins 54 of 60 at depth 7 against a plain depth 8 search | 60 games |

## Deep Q-networks

Both use replay memory and a target network, and are trained with Adam.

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

### Robot arm (`arm/`)

An arm with a five-finger hand, 22 joints, simulated with MuJoCo (loaded from jsDelivr).
82 inputs, two layers of 128 tanh units, 88 outputs: relax, hold, contract or extend for each joint,
ten times a second.

- **Rewards:** bringing the hand to the cube and touching it; for pushing, also bringing the cube to the circle.
- **Training:** done beforehand in Python (`arm/training/`); the page only runs the saved networks.

To retrain, from `arm/training/`: `pip install mujoco gymnasium stable-baselines3`, then
`python allena.py --compito tocca --passi 600000`,
`python allena.py --compito sposta --passi 2000000 --da rete_tocca.zip` and
`python build.py touch=rete_tocca.zip push=rete_sposta.zip`.

## NEAT (NeuroEvolution of Augmenting Topologies)

### Fox run (`fox/`)

150 foxes run the same course. The best ones breed, and mutation changes weights, adds connections and
adds neurons. The algorithm is in `fox/neat.js`.

- **Inputs:** distance to the next obstacle, its top, bottom and width, speed, the fox's height.
- **Outputs:** jump, slide. A slide has a fixed length, so a fox cannot stay down.
- **Fitness:** how long the fox survives, minus 0.2 for every frame it spends sliding. No gradients are used.

### Growing creature (`creature/`)

A single ball that evolves a body and a way to move it, through a course with logs, steps and walls
that break. Physics is in `creature/sim.js`; NEAT is shared with Fox run.

- **Body network:** asked about every place on a triangular grid: grow a part here? Is this link a muscle?
- **Muscle network:** the same one drives every muscle, from where the muscle is, a clock, ground contact,
  height and the next obstacle.
- **Fitness:** distance covered, plus damage done to walls, minus a little per part.
- **Limit:** the largest allowed body starts at 3 parts and grows to 18 over the generations.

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
