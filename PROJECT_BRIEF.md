# Draw Walk — Claude handoff

**The owner is not attached to ANY method, model, language, architecture or parameter. The idea is what matters. Challenge all suggested approaches and choose the best practical implementation.**

## Conversation and goal
We began with a thought experiment: a pen randomly walking for years might eventually draw recognizable shapes or even images. This relates to the infinite monkey theorem and pareidolia. Any achievable finite sequence with nonzero probability will almost surely occur given infinitely many independent opportunities, but practical waiting times may be enormous. A continuous pen cannot produce every arbitrary image, and a finite canvas eventually saturates.

The owner proposed independent square canvases: a pen is confined to a square, takes a random number of steps, then starts a fresh square. How many squares before something recognizable, such as a dog, appears? How can we cheaply and accurately detect resemblance to anything?

**First experiment: actually generate one million independent random walks, each with a randomly selected step count, score each against a broad range of objects, and find the drawing with the highest classifier similarity to whatever object it predicts. Dog is just an example, not the target.** No simulation was completed in ChatGPT; there are no measured results yet.

## Candidate methods (all optional)
- Baseline: 128x128 square, black continuous line on white, random start, uniform random 20–500 steps, eight equally likely directions, fixed step length. Explicitly define boundary handling. Explore step lengths, turn distributions, directional persistence, resolution and step-count distributions. Too few steps may lack complexity; too many create scribbles.
- Generator must remain random, not intentionally draw objects or use classifier feedback to construct individual drawings. AI is curator, not artist. Keep baseline separate from variants.
- NumPy/Numba, compiled code or GPU generation; batched rasterization and inference. Inspect hardware and benchmark.
- Optional OpenCV geometric filtering of trivial lines or dense blobs; track rejection counts and potential bias.
- Sketch classifier trained on Google's Quick, Draw! dataset (345 categories, roughly 50 million sketches); verify checkpoint availability and licensing. Alternatively CLIP or other embeddings with broad object prompts, cached text embeddings and batched inference. Choose better methods if available.
- Optional independent local vision-language model such as Qwen-VL to review finalists. Prefer inexpensive local computation, no paid API requirement.
- Stream top-K results (suggested 100), rather than store a million full images. Preserve seeds, exact paths, step counts, predicted labels, scores and configurations. Consider checkpoint/resume.

## Accuracy and science
A forced-choice classifier labels even meaningless noise. The maximum of a million scores is especially susceptible to false positives and model artifacts. Raw confidence/similarity is not a calibrated probability of human recognition. Calibrate on held-out random scribbles and real sketches, allow rejection, use independent models or human review, and distinguish highest classifier score from most recognizable drawing. Consider category-specific calibration and measure any filtering bias.

If genuine recognition probability is p per independent drawing, expected waiting time is 1/p, and probability of at least one match in N drawings is 1-(1-p)^N. For rare matches, approximately 3/p trials give 95% chance. Actual dog/any-object probability is unknown; measure it empirically with explicit recognition criteria. Zero verified matches in one million independent trials gives an approximate 95% upper bound of 3 per million for that fixed criterion, assuming reliable detection. Previously discussed hypothetical rates and processing speeds were illustrative, not measured.

## Deliverables
Implement and actually run the experiment, not just plan it. Provide reproducible code, configurable parameters, smoke tests and benchmarks, winner image and gallery of runners-up, machine-readable scores/seeds/paths, hardware/model/version/configuration, actual generated/scored/rejected counts, elapsed time and limitations. If blocked, explain and provide a reproducible command. Evaluate whether finalists are recognizable to humans. Future extension: reproduce selected trajectories with a physical polargraph plotter or maintain a gallery of art discovered in randomness.

The central question is how frequently recognizable meaning emerges from random pen movements. Optimize for learning something real about that question, not loyalty to any suggested method.
