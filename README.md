# Learning machines

Small neural networks that learn to play games in the browser, written in plain JavaScript
with no build step. Only the robot arm uses a library, the MuJoCo physics engine.

**Live:** https://michael-bani.github.io/learning-machines/

Every demo except the robot arm can learn from zero while you watch, or load a saved network.

## Layout

```
index.html          home page
style.css
common/             Python shared by several demos (DQN, NEAT, weight export)
snake/              one folder per demo:
car/                  index.html  page
moon/                 main.js     game, network and interface
fox/                  style.css   styles
creature/             brain.js    saved network
2048/                 train/      Python training
four/
arm/
```

To run it locally, start a web server in this folder (`python3 -m http.server`) and open
http://localhost:8000.

## Training

Each demo has its own `train/` folder with the game and the training algorithm in Python: PyTorch for DQN
and PPO, numba for the n-tuple networks, plain Python for NEAT, stable-baselines3 for the robot arm. The
weights loaded by the pages come from these scripts.

```
pip install -r requirements.txt
python snake/train/train.py                          # train and evaluate
python snake/train/train.py --eval snake/brain.js    # evaluate the published weights
python snake/train/train.py --out snake/brain.js     # train and replace them
```

Results on two CPU cores:

| Demo | Method | Result | Test |
|---|---|---|---|
| `snake/` | DQN | 65 food on average, 100 at most | 200 games |
| `car/` | double DQN | 99% arrive | 500 trips |
| `moon/` | PPO | 99% land | 1,000 flights |
| `arm/` touch | PPO | 100% touch the cube | 200 episodes |
| `arm/` push | PPO | 90% reach the circle | 200 episodes |
| `fox/` | NEAT | reaches the 20,000 frame limit | 20 courses |
| `creature/` | NEAT | score 1094 (distance plus wall damage), generation 472 | replay |
| `2048/` | n-tuple, TD(0) | 93% reach 2048 | 1,000 games |
| `four/` | n-tuple, self-play | wins 57 of 60 at depth 7 against a plain depth 8 search | 60 games |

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
- **Tasks:** touch the cube, push it onto a circle, and pick up a ball, turn the hand over and keep the ball on the palm
  (94 inputs, two layers of 256 units; model in `arm/ball.xml`).
- **Training:** done beforehand in Python; the page only runs the saved networks. Touching and pushing are plain
  stable-baselines3 PPO. `prendi.py` is the environment for picking up the ball.

#### How the pick-up was taught

Picking up is **not pure PPO**. With rewards alone the network learned to touch the ball and never to grasp it,
so the grasp was taught in four steps:

1. **Stages, from the end backwards.** PPO first learned to hold the ball on a palm already facing up, then to
   turn the hand over with the ball already in the fingers (about 95% success).
2. **A hand-written teacher** (`istruttore.py`). It uses the same four actions per joint as the network: reach
   from above, lower, close the fingers, lift in small steps and turn the wrist 180 degrees. The finger pose that
   holds the ball was found by a random search with mutation, not by the network. The teacher succeeded in roughly
   80% of attempts.
3. **Imitation (DAgger).** The network copied the teacher by supervised learning. After each round the network
   drove, the teacher labelled what it would have done in the states the network reached, and those labels were
   added to the data. This reached 73%.
4. **PPO fine-tuning.** Starting from the imitating network, PPO rewarded the ball being on the palm, lifted and
   with the palm facing up. After about 1.4 million steps it held the ball in 99% of 200 test episodes.

The imitation and grasp-search scripts are not in this repository, so `train.py` alone does not reproduce the
pick-up network; `pick.zip` is the final result.

To retrain, from `arm/train/`:

```
python train.py --task touch --steps 600000
python train.py --task push --steps 2000000 --resume touch.zip
python export.py touch=touch.zip push=push.zip pick=pick.zip
```

## NEAT (NeuroEvolution of Augmenting Topologies)

### Fox run (`fox/`)

150 foxes run the same course. The best ones breed, and mutation changes weights, adds connections and
adds neurons. The algorithm is in `fox/neat.js`.

- **Inputs:** distance to the next obstacle, its top, bottom and width, speed, the fox's height.
- **Outputs:** jump, slide. A slide has a fixed length, so a fox cannot stay down.
- **Fitness:** how long the fox survives, minus 0.2 for every frame it spends sliding. No gradients are used.

### Growing creature (`creature/`)

A single ball that evolves a body and a way to move it, through a course with logs, steps, two pits and
walls that break. Physics is in `creature/sim.js`; NEAT is shared with Fox run.

- **Body network:** asked about every place on a triangular grid: grow a part here? Is this link a muscle?
- **Muscle network:** the same one drives every muscle, from where the muscle is, a clock, ground contact,
  height and the next obstacle.
- **Fitness:** distance covered, plus damage done to walls, plus 3 points for every pixel (up to 40) the
  lowest part is lifted off the ground near a pit, minus 1 per part, minus 25 times the average number of
  parts touching the ground.
- **Pits:** they start at 30% of their width and widen in eight stages, each time the best creature of a
  generation crosses the first one. Creatures get past the narrower pits so far; they use little ground contact, but not real legs.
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
