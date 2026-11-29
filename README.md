# P-5L

**Pipeline for Lightweight Large Language Models for Low-power Local Systems**

P-5L is a pipeline that progressively compresses large language models (LLMs) to enable the use of high-performance language models on low-power local systems with limited computational resources, such as mobile and embedded devices.

P-5L integrates the following three lightweight technologies to reduce model size, computational cost during inference, and memory usage while maintaining model performance.

- Black-box large language model knowledge distillation using only natural language outputs, without access to the teacher model's parameters or output probability distributions.
- Large language model parameter compression that reduces model size while maintaining high expressive power.
- Efficient large language model inference for fast computation and reduced memory usage.

![P-5L Pipeline](./blob/figures/structure.png)

These three technologies are modularized and applied sequentially, allowing the pipeline to be adapted to different language models and the available computational resources of target local systems.

# Authors

#### Principal Investigator (PI)

- Professor Hwanjo Yu ([hwanjoyu@postech.ac.kr](mailto:hwanjoyu@postech.ac.kr))

# License

The code is licensed under the [MIT License](./LICENSE).
