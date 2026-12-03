# Handwritten Digit Recognizer from Scratch

A neural network that reads handwritten digits. I built it in plain Python with no ML libraries: every forward pass, blame calculation and weight update is my own code. It started as a single perceptron learning an AND gate and grew into a 64-16-10 network that recognizes digits it has never seen.

| Result | Value |
|---|---|
| Network | 64 inputs → 16 hidden → 10 outputs (1,210 parameters) |
| Training accuracy (10 passes) | 96.2% |
| Test accuracy on 400 unseen images (10 passes) | 86% |
| Test accuracy on 400 unseen images (30 passes) | 89–92% |
| Libraries used for the network | None. scikit-learn is only used to load the dataset |

![The trained 64-16-10 network](images/stage5_network.png)

---

## Project structure

Every stage of the project is here, in the order I built it, as I wrote it at the time. The earlier stages include my mistakes, because those mistakes are part of how I learned. Each one is explained under "How I got here".

| Folder | What it is | Status |
|---|---|---|
| `01-perceptron/` | My first single perceptron, learning an AND gate | First attempt. The weights blow up, because it uses the raw sum instead of a 0/1 guess and the error sign is reversed |
| `02-xor-from-gates/` | XOR built from a trained OR gate and a NAND gate (AND with its output flipped), with only the output gate learning | Works. Learns output weights $(5, 3, -7)$ |
| `03-madaline/` | MADALINE Rule II: all three gates learning by flipping the least-confident hidden gate | Unfinished. Close to working, but stuck at 2 of 4 correct with these starting weights |
| `04-backprop-xor/` | Backpropagation with sigmoids, learning XOR from scratch | Works. Outputs `[0, 1, 1, 0]` |
| `05-digits/` | The 64-16-10 handwritten digit network | Works. 89–92% on 400 unseen images |

---

## How it works

```mermaid
flowchart LR
    A["8×8 image<br/>64 pixel values"] --> B["16 hidden neurons<br/>sigmoid"]
    B --> C["10 output neurons<br/>one per digit"]
    C --> D["Prediction =<br/>largest output"]
```

**Input.** Each image is 8×8 pixels, flattened into 64 numbers from 0 (blank) to 16 (fully dark), read row by row.

**Hidden layer.** Each of the 16 hidden neurons takes all 64 pixels, computes a weighted sum plus a bias, and squashes it with a sigmoid:

$$z_j = \sum_{p=1}^{64} v_{pj}\,x_p + b_j, \qquad h_j = \sigma(z_j) = \frac{1}{1+e^{-z_j}}$$

**Output layer.** Each of the 10 output neurons takes all 16 hidden values the same way. The prediction is the digit whose output is largest.

**Training (backpropagation).** Each label is one-hot encoded (a 3 becomes `[0,0,0,1,0,0,0,0,0,0]`). For every image, the network works out how much each neuron is to blame for the error, then nudges every weight to reduce it.

Output blame:

$$\delta_k = (y_k - o_k)\,o_k(1-o_k)$$

Hidden blame (each hidden neuron collects blame from all 10 outputs it feeds):

$$\delta_j = h_j(1-h_j)\sum_{k=0}^{9}\delta_k\,w_{jk}$$

Updates:

$$w_{jk} \mathrel{+}= \eta\,\delta_k\,h_j \qquad v_{pj} \mathrel{+}= \eta\,\delta_j\,x_p \qquad b \mathrel{+}= \eta\,\delta$$

All blames are calculated before any weight changes, because the hidden blame needs the old output weights.

---

## How I got here

I learned this from first principles, one step at a time. Each step taught me something the next one needed.

### 1. A single perceptron
My first model was one neuron: multiply each input bit by a weight, add a bias, and output 1 if the sum is positive. When it was wrong, I nudged the weights:

$$w_i \leftarrow w_i + \eta\,(y - \hat{y})\,x_i$$

It learned AND, OR and NAND. Some things I worked out along the way:
- **Why the bias is needed.** Without it, the input $(0,0)$ always sums to 0, so the separating line is stuck going through the origin.
- **Why the update adds instead of multiplying.** Multiplying by the error would wipe every weight to zero after a correct answer.
- **The learning rate doesn't matter here.** With weights starting at 0, $\eta$ only scales the whole sum, so it never changes a prediction.
- **There are many valid answers.** My AND gate learned $(3, 5, -7)$ one run and $(1, 2, -2)$ another. The perceptron stops at the first line that works, not the best one, so I learned to compare solutions by their **margin** (distance from the line).

My first attempt (`01-perceptron/`) is kept as I wrote it. Running it shows why the details above matter: with the raw sum in the update and the error sign reversed, every correction made the weights bigger.

![Stage 1 final weights](images/stage1_perceptron.png)

### 2. Hitting the XOR wall
A single perceptron can't learn XOR, because no single straight line separates its outputs. This is the limitation Minsky and Papert proved in *Perceptrons* (1969). I watched the weights change forever without settling.

### 3. Building XOR from gates
XOR can be built from gates I'd already trained: $\text{XOR} = \text{AND}(\text{OR}, \text{NAND})$. I wired two hidden perceptrons into an output perceptron and trained only the output. This showed me what a hidden layer really does: it **folds the input space** so that $(1,0)$ and $(0,1)$ land on the same point, turning XOR into an AND problem that one line can solve. It also showed why you need a nonlinearity between layers: without it, stacked layers collapse into a single straight line.

![Stage 2 network with final weights](images/stage2_xor_gates.png)

### 4. Training the hidden layer with MADALINE Rule II
To make the hidden gates learn on their own, I implemented Widrow's MADALINE Rule II (1988). When the output is wrong, try flipping the least-confident hidden gate (smallest $|z|$). If that fixes the answer, train that gate; if not, try the other one; otherwise train the output. The idea behind it is the "minimal disturbance" principle: fix the mistake while changing as little as possible.

It works, but only from about 1 in 4 random starts. The rest get stuck, for example with a hidden gate that outputs the same value for every input.

My version (`03-madaline/`) shows exactly that failure. From these starting weights, $h_1$ outputs 1 for every input and $h_2$ just copies $x_1$, so the hidden layer can't separate the XOR cases and only the output weights keep moving:

![Stage 3 final weights](images/stage3_madaline.png)

### 5. Backpropagation on XOR
I replaced the step function with a sigmoid and used calculus (the chain rule) to share blame backward through the network. This learned XOR from scratch from about 14 of 20 random starts, and it escaped starting weights that MADALINE couldn't.

Rounding each hidden neuron's output to 0 or 1 shows the gates it invented for itself. Instead of my hand-picked OR and NAND, it built **NOR** and **NAND**, then learned "NAND and not NOR", which is XOR:

![Stage 4 network with final weights](images/stage4_backprop_xor.png)

The left plot shows the network's output for every point between the four corners: a diagonal band of 1s that only a two-line network can draw. The right plot shows the training error. It sits on two flat **plateaus** before suddenly dropping, which is typical of XOR:

![Stage 4 output surface and training error](images/stage4_surface_and_error.png)

### 6. Experiments on the 2-2-1 network
- **All 16 two-input truth tables.** The 14 that a single straight line can separate learned in 1–33 passes and never failed. XOR and XNOR, the only two that need the hidden layer, took 257–270 passes and failed on 6 of 20 random starts. My measurements matched the 1969 theory.
- **Learning rate.** $\eta = 10$ learned fastest. At $\eta \ge 20$, the first steps were so large that neurons **saturated** (got stuck confidently wrong, with a slope near zero) and never recovered.
- **Stopping rules.** Adding up the signed blame stopped training at pass 13 with 3 of 4 answers wrong, because positive and negative errors cancelled out. Measuring how far each output was from its target fixed it.

### 7. Scaling up to handwritten digits
I grew the network to 64-16-10 and switched to lists of weights with nested loops, so the size of each layer is a single number I can change. The main new idea is that each hidden neuron now gets blame from **all 10** outputs it feeds.

Drawing each hidden neuron's 64 weights as an 8×8 picture shows what it learned to look for. Some respond to strokes in particular places (hidden 7 and 13 favour a vertical stroke down the middle, like a 1), and others respond to curves or to empty space:

![Hidden-layer weights as images](images/stage5_hidden_weights.png)

Each output digit then combines the hidden neurons it trusts (blue) and is pushed down by the ones that suggest a different digit (red):

![Output-layer weights](images/stage5_output_weights.png)

### 8. Measuring it honestly
My first accuracy number was measured on the same images the network trained on, which only shows memorization. I held back the last 400 images, never trained on them, and tested on those separately. The gap between 96.2% (training) and 86% (test) is **overfitting**. Testing after every pass showed that more training helped: accuracy climbed to about 90% by pass 9 and then levelled off at 89–92%.

![Test accuracy by pass](images/stage5_test_accuracy.png)

(This chart and the weight images come from one training run with Python's random seed set to 0, so they can be reproduced. Other runs land within a few percent.)

---

## Why the blame equations make sense

Each neuron's blame, $\delta$, answers one question: **if this neuron's sum $z$ had been a little higher, would the error have gone up or down, and by how much?** Every equation is built from simple factors that each have a plain meaning.

### Output neuron

$$\delta_k = \underbrace{(y_k - o_k)}_{\text{how wrong}}\;\cdot\;\underbrace{o_k(1-o_k)}_{\text{how movable}}$$

- **How wrong, and which way:** $y_k - o_k$ is positive if the output was too low (push it up) and negative if it was too high (push it down). A bigger miss gives a bigger correction.
- **How movable:** $o_k(1-o_k)$ is the slope of the sigmoid. It is largest ($0.25$) when the output is $0.5$, where a small change in $z$ moves the output a lot. It is close to 0 when the output is pinned near 0 or 1, where changing $z$ barely does anything. There's no point blaming a neuron for something it can't change.

### Hidden neuron

$$\delta_j = \underbrace{h_j(1-h_j)}_{\text{how movable}}\;\cdot\;\sum_{k=0}^{9}\underbrace{\delta_k}_{\text{what output } k \text{ wants}}\cdot\underbrace{w_{jk}}_{\text{how much } k \text{ listens to } j}$$

A hidden neuron has no target of its own, so it gets its blame second-hand from the outputs it feeds:

- **What each output wants:** $\delta_k$ says whether output $k$ wants to go up or down, and how badly.
- **How much that output listens to this neuron:** the weight $w_{jk}$. If output 3 relies heavily on hidden neuron 5, then neuron 5 gets a large share of output 3's complaint. If the weight is near 0, neuron 5 had nothing to do with it and gets no blame from it.
- **The sign of the weight flips the request.** If the connection is negative, raising the hidden neuron *lowers* the output. So when the output wants to go up, the hidden neuron is told to go *down*.
- **Adding them up:** one hidden neuron affects all 10 outputs, so it collects all 10 requests. If two outputs want opposite things from it, they partly cancel. The sum is the hidden neuron's best compromise.
- **How movable:** the same sigmoid slope as before, for the same reason.

### Weight updates

$$\Delta w = \eta\;\cdot\;\underbrace{\delta_{\text{to}}}_{\text{blame of the neuron it feeds}}\;\cdot\;\underbrace{\text{input}_{\text{from}}}_{\text{how active its source was}}$$

A weight only gets credit or blame in proportion to how much signal actually flowed through it. If a pixel was blank ($x_p = 0$), the weights from that pixel had no effect on this image's answer, so they don't change at all. This is the same rule as the perceptron's $w \mathrel{+}= \eta\,(y-\hat{y})\,x$. Backpropagation adds the slope factor and the passing of blame backward.

### Why it's called backpropagation

All of this comes from the chain rule. The effect of a weight on the error is the product of each link in the chain between them. The output blame is computed once and then **reused** for every hidden neuron, so blame flows backward one layer at a time instead of being recalculated from scratch for every weight. That reuse is what makes training large networks practical.

---

## Results

**Learning rate on the digits network** (training accuracy after 10 passes, unscaled pixels):

| Learning rate | Result |
|---|---|
| 0.01 | Stuck at about 6%. The outputs settled into "always say 0" before the hidden layer learned anything |
| 0.1 | About 95% |
| 0.5 | Unstable, jumping between about 30% and 60% |

**Test accuracy by pass** (400 held-out images):

| Passes | Test accuracy |
|---|---|
| 0 | 10% (random guessing) |
| 5 | 87% |
| 9 | 90% |
| 10–30 | 89–92% (plateau; swings of ±1–2% are a few images) |

---

## Testing it on my own handwriting

I made a small drawing pad web page that turns a drawn digit into the same 64 values the dataset uses. The original digits were scanned as 32×32 black-and-white bitmaps, and each 4×4 block was counted to give a value from 0 to 16. The pad copies that process: it crops the drawing, fits it into a 32×32 square, redraws it with a pen about 5 pixels wide, and counts each block. It then runs the trained Stage 5 network on the result.

![The drawing pad](images/drawing_pad.png)

One drawing of each digit, the 8×8 values the network actually sees, and its guess:

![Ten drawn digits and the network's guesses](images/drawn_digits.png)

It got 9 of 10. The miss is the most interesting result: the 8 was read as a 0, even though both loops are still clear in the 8×8 values. My guess is that the network leans on the strong left and right edges that 0s and 8s share. Output 8 came second.

![The 8 that was read as a 0](images/drawn_digit_miss.png)

Drawn digits are cleaner and more regular than the scanned handwriting the network trained on, so they are a slightly different kind of data. Collecting a few hundred of my own and testing on them would show how well the network generalises to a new writer.

### Messier handwriting

Neat digits are easy, so I also tested deliberately messy ones. Each digit was distorted with a random slant, stretch, tilt and wobble, and some strokes stop short:

![Messy and very messy drawn digits](images/drawn_digits_messy.png)

![Accuracy for neat, messy and very messy digits](images/messiness_accuracy.png)

Accuracy falls from 9/10 (neat) to 7/10 (messy) and 6/10 (very messy). The mistakes show what the network relies on:
- **The messy 1 was read as a 7,** because its curled top looks like a 7's crossbar.
- **The very messy 9 was read as a 1.** Its loop is small and the digit is tall and thin, so after cropping it is mostly one vertical stroke.
- **Some mistakes are confidently wrong:** the very messy 0 was called a 4 with an output of 0.98. A high output only means the network is sure, not that it is right.
- **A few very messy digits** (the 3 and the 4) are hard for a person to read too.

Shifted, slanted and stretched copies of the training images (data augmentation, in Next steps) target exactly this kind of mistake.

---

## Bugs that taught me something

- **`[[0]*64]*16` makes one list, not 16.** Python repeats a reference to the same inner list, so every neuron shared the same weights and stayed identical. I fixed it by building a new inner list for each neuron.
- **Starting all weights the same.** Identical neurons get identical updates and never become different (the symmetry problem). Random starting weights fix it.
- **Large starting weights saturate the sigmoid.** With 64 inputs, small weights add up to a big sum, so I start weights at about $\pm 0.01$.
- **Swapping values in place and swapping them back** in MADALINE erased the error before training could use it. Testing with temporary values instead of changing the real ones removed a whole class of bugs.

---

## Next steps

### Better accuracy
- [ ] **Scale the pixels** to the 0–1 range so every layer learns at a similar speed.
- [ ] **Cross-entropy loss.** Drop the slope term from the output blame so that confidently wrong outputs get the largest correction instead of the smallest.
- [ ] **Softmax outputs,** so the 10 outputs act as probabilities that add up to 1.
- [ ] **Shuffle before splitting.** The dataset was written by 43 people and may be grouped by writer, so my last-400 test set may be mostly unseen handwriting.
- [ ] **Data augmentation.** Add training copies shifted one pixel in each direction.
- [ ] **Weight decay** and **early stopping** (saving the weights from the best test pass) to reduce overfitting.
- [ ] **Hidden layer size sweep.** Try 4, 8, 16, 32 and 64 neurons, and chart test accuracy against size.
- [ ] **Speed.** Rewrite the nested loops as matrix multiplication, $\mathbf{z} = W\mathbf{x} + \mathbf{b}$, with NumPy.

### Into hardware
The end goal is to run this network on my Tang Nano 9K FPGA.
- [ ] **Quantization.** Convert the trained weights to small integers and measure how much accuracy that costs.
- [ ] **Binarized neural network** (Courbariaux et al., 2016). Restrict every weight and activation to $\pm 1$. Each multiplication then becomes a single XNOR gate and each sum becomes a popcount, so no hardware multipliers are needed.
- [ ] **Verilog inference.** Store the weights in on-chip memory and use a state machine that steps one multiply-accumulate unit through every weight (time-multiplexing), the same as the nested loops in hardware form.
- [ ] **Testbench** that checks the Verilog output matches the Python output on every test image.
- [ ] **On the board.** Send images over UART and show the predicted digit on the LEDs. Report accuracy, latency in clock cycles, and resource usage.
- [ ] **Perceptron on my own CPU.** The perceptron's forward pass and update are just conditional adds and a sign check, so it can run on my 8-bit CHUMP CPU with no multiply instruction.

### Further projects
- **Tsetlin machine.** A logic-based learner with no gradients and no floating-point math. It learns AND-clauses of input bits using small counters, which suits hardware very well.
- **MNIST.** 28×28 digits (784 inputs, 60,000 training images), a step up in scale.
- **Convolutional layer.** Share weights across positions in the image, so a stroke is recognized wherever it appears.

---

## Running it

```
py -m pip install scikit-learn
py 05-digits/digits_nn.py
```

It prints the test accuracy (as a percentage) before each of the 30 training passes. Stages 01–04 need no libraries: run them with `py <folder>/<file>.py`.

## Dataset
The 8×8 digits from the UCI *Optical Recognition of Handwritten Digits* dataset (Alpaydin & Kaynak, 1998), loaded with `sklearn.datasets.load_digits`: 1,797 images of the digits 0–9.

## References
- Rosenblatt, F. (1958). The perceptron.
- Minsky, M. & Papert, S. (1969). *Perceptrons*.
- Widrow, B. & Winter, R. (1988). Neural nets for adaptive filtering and adaptive pattern recognition (MADALINE Rule II).
- Rumelhart, D., Hinton, G. & Williams, R. (1986). Learning representations by back-propagating errors.
- Courbariaux, M. et al. (2016). Binarized neural networks.
