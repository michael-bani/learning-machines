# Learning machines

Open `index.html` to pick a demo.

## Snake that learns in your browser (`snake.html`)

A deep Q-network that learns to play Snake live on the page. No libraries, no server.

- Network: 11 inputs, 256 ReLU units, 3 outputs (straight, right, left)
- Forward pass, backpropagation and the Adam optimizer in plain JavaScript
- Replay memory, a target network and decaying exploration
- Watch the inputs and Q-values, change the rewards, or race the trained snake

## Known limit
The network only senses danger next to its head, so a long snake can trap itself.
A convolutional network over the whole board would be the next step.

## Self-driving cars (`cars.html`)
Draw a road and watch 50 small networks (6 inputs, 8 hidden, 2 outputs) evolve to drive it.
Learning is by selection and mutation, not backpropagation.

## Guitar chords (`guitar.html`)
A deep Q-network (98 inputs, two layers of 128, 156 actions) places four fingers and strums.
It learns 20 chords in four levels, gaining a finger at each level.
