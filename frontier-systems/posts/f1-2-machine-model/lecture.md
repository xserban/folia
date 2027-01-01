# Accelerators and networks

Source: https://xserban.github.io/folia/frontier-systems/posts/f1-2-machine-model/ · Version 0.31 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Zhao et al. 2025a, Table 5], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture follows the data from the inside of one accelerator to the network of a cluster, and asks what limits the speed at each step. This lecture builds on Lecture 1.1.*

## Introduction

The speed at which a model runs depends on more than the peak arithmetic rate of a chip. The operands have to be loaded from memory, and when a model is distributed over many chips, intermediate results have to be transferred between them. If the data arrive too slowly, the compute units are idle. Of two chips with the same peak rate, one can therefore run a model twice as fast as the other.

Lecture 1.1 showed how to count what a model requires: operations, bytes, and messages. This lecture describes the machine. It asks which rates a chip and its network can sustain, how these rates relate to each other, and how close a real machine comes to its data sheet.

**Running example.** The model and the machine are those of Lecture 1.1: 70 billion parameters in 16 bits, or 140 GB, and servers with eight NVIDIA H100 GPUs. Newer chips exist, but few have been measured as often by teams outside the company that makes them.

**Outline.** After a short background on latency and data sheets, §1 examines the inside of one chip, §2 number formats with fewer bits, and §3 the chips of five vendors. §4 and §5 follow the data out of the chip, first over each link and then through a whole network. §6 compares stated rates with measured ones. §7 applies these results to the design of one large model and to the choice of a machine. After a summary and open questions (§8, §9), §10 has exercises.

**To remember.** Identify three rates of a machine: arithmetic, memory bandwidth, and link bandwidth. The component that takes longest for the given work limits the speed.

## Background: latency and data sheets

**In short.** The time of a large transfer is determined by bandwidth, and that of a small one by latency. Latency differs widely between systems, so it has to be measured. Two figures from data sheets are comparable only if both use the same number format, treat sparsity in the same way, count the same directions of a link, and assume a clock frequency that the chip can sustain.

A machine is characterised by a few quantities: the rate of its arithmetic, and the bandwidth and latency of its memories and links. Vendors do not all specify them in the same way.

### Bandwidth and latency of a real network

Lecture 1.1 §4 models the time of a message as a fixed latency plus a time for each byte, and it assumes round numbers for both. This section gives measured latencies and applies them to a network card with a bandwidth of 50 GB/s.

DeepSeek measured a latency of 2.8 microseconds [Zhao et al. 2025a, Table 5] for 64 bytes between two servers on the same switch, measured between their CPUs. Other systems have a much higher latency. Between GPUs of the servers that Hugging Face rented from Amazon, which use another kind of network and the usual communication library, it was 40 to 53 microseconds [Hugging Face, Smol Training Playbook, We can see 4 such EFA devices per each PCIe switch, ‘GPU-to-GPU Internode Communication’].

The latency determines which messages count as small. At 2.8 microseconds, the latency and the transfer time of the bytes are equal for a message of 140 KB, whereas at 40 microseconds they are equal at 2 MB. The two measurements do not show how much of the difference is due to the network and how much to the software. An estimate should therefore use a latency that was measured between GPUs, on the same network and with the same software.

> **Calculation.** Message size for which latency and transfer time are equal, at 50 GB/s: 2.8 µs × 50 GB/s = 140 KB; 40 µs × 50 GB/s = 2 MB, and with 53 µs 2.6 MB

**To remember.** Bandwidth determines the time of a large transfer, and latency that of a small one. Latency can differ by more than a factor of ten between systems, so measure it.

### How to read a data sheet

A data sheet states the highest rate that a component can reach, under conditions that the vendor chooses. This is called the *peak* rate. A difference in conditions alone can change the value by a factor of two. Four conditions matter most.

- **Number format.** Arithmetic is faster in formats with fewer bits. The H100 is specified at 989 trillion operations per second (TFLOP/s) for 16-bit numbers, and at 1,979 for 8-bit numbers [Ambati and Diep 2025, AMD Architecture]. Compare rates only in the same format.
- **Dense or sparse.** Some chips can exploit *sparsity*: they skip zeros if at least half of the weights are zero in a fixed pattern. Vendors then state a second peak, twice as high. NVIDIA’s brief on its GB200, a module with two GPUs, gives 5 and 10 PFLOP/s for 16 bits in one line, dense and sparse [NVIDIA 2024, Blackwell technical brief, NVIDIA GB200 Superchip and GB200 NVL72]. A PFLOP/s is 1,000 TFLOP/s. Most models are dense, so the applicable peak of each of the two GPUs is 2,500 TFLOP/s.
- **One direction or both.** The link between the GPUs of an H100 server is specified with 900 GB/s in total [NVIDIA 2022, Hopper architecture post, NVIDIA H100 GPU key feature summary]. A GPU that only sends has half of this, 450 GB/s. The bandwidth of network cards is usually stated for one direction, but in bits: 400 Gb/s are 50 GB/s. [Calculation: Two units: 900 GB/s in both directions ÷ 2 = 450 GB/s in one; 400 Gb/s ÷ 8 bits = 50 GB/s]
- **Clock frequency.** A chip operates in *clock cycles*, and the peak assumes a certain number of cycles per second. If the chip reaches its limit of temperature or power, the clock frequency is reduced, and the attainable rate falls in proportion. For NVIDIA’s older A100, the peak assumes 1,410 MHz [Jouppi et al. 2023, Section 7.1 Do peak FLOPS/second predict real performance?]. In a benchmark run by Google, the average was 1,280 MHz, because the power was capped [Jouppi et al. 2023, Section 7.1 Do peak FLOPS/second predict real performance?], which leaves 91% of the peak. [Calculation: Clock frequency of the A100: 1,280 ÷ 1,410 = 91%]

**To remember.** Before comparing two rates, check the number format, whether they are dense or sparse, whether they count one direction or both, and the clock frequency they assume.

## 1. Inside one accelerator

**In short.** Nearly all arithmetic of an accelerator is performed by matrix units, which multiply small blocks of matrices. They are supplied by a memory hierarchy: small, fast memories on the chip, and a large, slower one beside it. The chip is fully utilised only if each number that is loaded is used many times, and the required number of uses differs from chip to chip. Even when the memory bandwidth is sufficient, other units on the chip can limit the rate.

A single accelerator can perform about a thousand trillion operations per second, but only if its operands arrive in time. This section describes the components of an accelerator and the conditions under which the memory can keep up, for GPUs, here from NVIDIA, and for Google’s TPUs.

### The parts of an accelerator

A matrix product consists of a very large number of multiplications and additions, of which a CPU would perform only a few at a time. An accelerator has matrix units, circuits that multiply two small blocks of numbers as one hardware operation. NVIDIA calls them tensor cores. On an H100 they provide 990 TFLOP/s in 16 bits, against 66 in 32 bits from the general-purpose units [How to Scale Your Model, Ch. 12, ¶7]. (Other sources give 989.)

The matrix units are located in *compute units*, parts of the chip that operate independently of each other. Each compute unit has its own small, fast memory. It also has some general-purpose units for all operations other than matrix products, for example additions or the functions between two layers. All compute units share one large memory, which is placed beside the chip in the same package. Figure 1 shows these components for an H100 and for a TPU.

The two designs differ mainly in the size of the compute units. An H100 has 132 of them, called *streaming multiprocessors* [NVIDIA 2022, Hopper architecture post, NVIDIA H100 GPU architecture in-depth], with four matrix units each. Google’s TPU v5p has two [How to Scale Your Model, Ch. 12, t4], also with four matrix units each. However, each of these is a systolic array, a grid of 128 × 128 cells [Jouppi et al. 2026, Improved Scale Over Time], with about 31 times the rate of a matrix unit of the H100.

> **Calculation.** One matrix unit of each chip: TPU v5p: 459 TFLOP/s ÷ 8 units = 57; H100: 989 TFLOP/s ÷ (132 × 4) units = 1.9; 57.4 ÷ 1.87 = 31

**Figure 1.** An H100 divides its arithmetic into 132 small compute units, and a TPU v5p into two large ones. In both, a small fast memory lies beside the matrix units, and a large slow memory lies outside the chip. The width of the paths to the cache and to the main memory represents their bandwidth. *Try:* select one component and compare it in the two chips. *Simplified:* areas are not to scale, and the units for other arithmetic and the links to other chips are omitted. The cache is drawn with a measured 9.4 TB/s. The 40 TB/s of the TPU’s fast memory are stated for a TPU without naming the generation, so compare only their order of magnitude.

**To remember.** Almost all arithmetic is performed by units that multiply small blocks of matrices. A GPU has many small compute units, which suit varied parallel work, and a TPU a few large ones, which suit large matrix products.

### The memory hierarchy

A single memory that is both large and fast cannot be built at a reasonable cost. A fast memory has to be located on the chip itself, close to the compute units, where area is limited. A large memory requires chips of its own and is connected through a limited number of wires.

Accelerators therefore have a *memory hierarchy*, several memories of increasing size and decreasing bandwidth. Closest to the matrix units, each compute unit has its own *fast memory*, which NVIDIA calls shared memory. At the next level, the H100 has one cache for all compute units. It keeps copies of recently loaded data, so that a repeated request need not leave the chip. Outside the chip lies the *main memory*, stacked memory chips called HBM, for high-bandwidth memory. It holds the parameters of the model.

| Memory of the H100             | Size                                                                               |                       Bandwidth, measured |                                   Latency, measured |
|:-------------------------------|:-----------------------------------------------------------------------------------|------------------------------------------:|----------------------------------------------------:|
| Fast memory, all compute units | 34 MB, 256 KB in each [How to Scale Your Model, Ch. 12, ¶12]                       |                             about 33 TB/s |         29 cycles [Li et al. 2026n, Table 3], 15 ns |
| Cache (L2)                     | 50 MB [NVIDIA 2022, Hopper architecture post, H100 L2 cache]                       | about 9.4 TB/s [Li et al. 2026n, Table 3] |       272 cycles [Li et al. 2026n, Table 3], 137 ns |
| Main memory (HBM)              | 80 GB [NVIDIA 2022, Hopper architecture post, H100 HBM3 and HBM2e DRAM subsystems] |       3.0 TB/s [Li et al. 2026n, Table 3] | about 481 cycles [Li et al. 2026n, Table 3], 243 ns |

The measurements are taken from a study of several NVIDIA chips (Li et al. 2026n). It states latency in clock cycles, and one cycle takes about half a nanosecond (0.5 ns). The bandwidth of the fast memory was measured for one compute unit and is multiplied here by 132. A program can use a part of this memory as a cache. The sizes are from NVIDIA and from *How to Scale Your Model* (NVIDIA 2022, Hopper architecture post) (How to Scale Your Model, Ch. 12).

> **Calculation.** Values of the table: Fast memory: 132 × 256 KB = 34 MB; 132 × 127.9 bytes in each cycle × 1.98 GHz = 33 TB/s; Latency at 1.98 GHz: 29 cycles = 15 ns, 272 cycles = 137 ns, 481 cycles = 243 ns

From the first row to the last, the capacity increases by a factor of more than two thousand, while the bandwidth falls to about a tenth and the latency increases. For the main memory, 243 ns is the favourable case of consecutive addresses. With random access the latency is about twice as high [Li et al. 2026n, Table 3]. A program therefore loads data in large, contiguous blocks, well before they are needed.

**To remember.** Memories close to the matrix units are fast and small. Load data from the main memory early and in large contiguous blocks.

### Reuse of data on the chip

Lecture 1.1 §1 showed that many tokens can share one reading of the weights. The same principle of data reuse applies a second time on the chip, on a much smaller scale, because even the fast memory is too slow if every number is used only once.

**A small example.** Consider the product of two tiles of 4 × 4 numbers. The matrix unit receives 32 numbers, 16 for each tile. It then performs 64 multiplications and 64 additions, 128 operations in all, or four for each number. With tiles of 8 × 8 it receives 128 numbers and performs 1,024 operations, which is eight for each number. Doubling the side of the tile doubles the number of operations per number loaded.

> **Calculation.** Reuse in a product of two tiles: 4 × 4: 2 × 16 = 32 numbers, 4 × 4 × 4 = 64 multiplications and 64 additions, 128 ÷ 32 = 4; 8 × 8: 2 × 64 = 128 numbers, 2 × 512 = 1,024 operations, 1,024 ÷ 128 = 8

Now let the 4 × 4 tile be multiplied by a single column of four numbers, a matrix–vector product. Each number of the tile is used for one multiplication and one addition, and then it is no longer needed. A larger tile does not increase the reuse, because every additional number is again used only once.

The first case corresponds to training and to the processing of a prompt (prefill), where many tokens are multiplied by the weights together. The second corresponds to the generation of text for one user, one token after another (decode).

**To remember.** Estimate how often each loaded number is reused. If it is used only once, the memory bandwidth limits the chip.

The tile size that an H100 requires

A tile must have a certain minimum size to keep an H100 fully utilised, and this size can be derived. Let two tiles of $q \times q$ numbers be multiplied, in 16 bits. The product can be accumulated in $q$ steps. In each step the unit takes one column of the first tile and one row of the second, $q$ numbers from each, and multiplies every number of the column by every number of the row (an outer product). This is $q^{2}$ multiplications, followed by $q^{2}$ additions to the accumulated result. A step thus loads $2q$ numbers, or $4q$ bytes, and performs $2q^{2}$ operations:

$$
\frac{2q^{2}}{4q} = \frac{q}{2}
$$

operations per byte. A tile of 128 × 128 reaches 64. To utilise an H100 fully from its main memory, about 295 are required, or 4.6 times as many.

The remaining factor is obtained by sharing. Tiles that are horizontal neighbours in the result need the same rows, and vertical neighbours need the same columns. If a square of 5 × 5 tiles is computed at about the same time, each row and each column serves five tiles, and the ratio rises to 320.

The shared bytes are then supplied by the cache, which has a bandwidth limit of its own. At 9.4 TB/s it requires about 105 operations per byte, which is also more than 64. Even the cache therefore cannot supply every tile with its own copy of the data at the full rate. A tile twice as wide and twice as high gives 128 and is sufficient. So does a square of 2 × 2 tiles, in which each row and each column serves two. With 12 TB/s the cache requires 82, and tiles still have to share.

> **Calculation.** Tiles on the H100: One tile of 128 × 128: 128 ÷ 2 = 64 operations per byte; Main memory: 989 ÷ 3.35 = 295, and 295 ÷ 64 = 4.6; 5 × 5 tiles together: 5 × 64 = 320; Cache: 989 ÷ 9.4 = 105, with 12 TB/s 82; Tile of 256 × 256: 256 ÷ 2 = 128

**To remember.** A 128 × 128 tile alone does not provide enough reuse. Neighbouring tiles have to share data as well.

### Balance of arithmetic and memory

The *balance point*, or ridge point, is the number of operations a chip can perform while one byte arrives from the main memory. Lecture 1.1 §2 explains it, together with the roofline model. For the H100 it divides 989 TFLOP/s [Shah et al. 2024, Section 3.1 Producer-Consumer asynchrony through warp-specialization and pingpong schedul…] by 3.35 TB/s [Shah et al. 2024, Table 1], which gives 295 operations per byte. With the measured bandwidth of 3.0 TB/s it is 330. Work with a lower arithmetic intensity, that is, with fewer operations per byte, is *memory-bound*, and work with a higher one is *compute-bound*.

> **Calculation.** Balance point of the H100: 989 ÷ 3.35 = 295 operations per byte; 989 ÷ 3.0 = 330

Two chips can now be compared on the same work. When a model generates text for several users in one batch, each reading of the weights serves all of them. Counting only the weights, 200 users give an intensity of 200 operations per byte. A TPU v5p has its balance point at 166, so the work is compute-bound and the chip reaches its peak of 459 TFLOP/s. On the H100, with a balance point of 295, the same work is memory-bound. The H100 nevertheless reaches 670 TFLOP/s, because its memory has a higher bandwidth. The chip that waits for its memory is the faster one.

> **Calculation.** Two chips with 200 operations per byte: TPU v5p: 459 ÷ 2.765 = 166, less than 200, so the peak of 459 TFLOP/s; H100: 3.35 TB/s × 200 = 670 TFLOP/s, or 68% of the peak

Figure 2 shows both rooflines and counts only the weights. In practice every user also requires a KV cache, which is not shared and which Lecture 1.1 §2 adds. With long contexts, the work then remains memory-bound however many users are added.

**Figure 2.** The rooflines of two chips that generate text for many users. With 200 users, a TPU v5p is fully utilised, while an H100 is still memory-bound and is nevertheless faster. Each chip has its own balance point, above which the arithmetic limits the rate. *Try:* increase the number of users until the H100 is fully utilised too. Then add one of the newer chips of §3 and compare its balance point. *Simplified:* all rates are peaks from data sheets, for 16-bit numbers. The KV caches are omitted.

**To remember.** The balance point determines whether given work is memory-bound on a chip. The rate it reaches depends on the bandwidth and the peak arithmetic rate themselves.

### Other limits inside the chip

A program uses more than the matrix units and the main memory. It also reads from the fast memory of its compute unit, and it requires functions such as the exponential, which are evaluated by separate units.

The throughput of these components does not increase at the same pace. The B200 belongs to the generation after the H100. In each of its compute units the throughput of the matrix units doubled per clock cycle [Zadouri et al. 2026, Section 2.2 GPU Hardware Characteristics and Execution Model, ‘Shifting bottlenecks’]. That of the unit for exponentials remained the same [Zadouri et al. 2026, Section 2.2 GPU Hardware Characteristics and Execution Model, ‘Shifting bottlenecks’], as did the read throughput of the fast memory [Zadouri et al. 2026, Section 2.2 GPU Hardware Characteristics and Execution Model, ‘Shifting bottlenecks’].

*Attention* compares each token with earlier ones and converts the results into weights that add up to one, with the softmax function, which requires an exponential for every pair of tokens. By a simplified count, on the B200 the exponentials take as long as the matrix products [Zadouri et al. 2026, Section 3.1 Attention forward pass, ‘3.1.1 Feeds and Speeds’] in a typical case. A later chip of the same generation, the B300, doubled their throughput [Zadouri et al. 2026, Section 2.2 GPU Hardware Characteristics and Execution Model, ‘Shifting bottlenecks’]. Lecture 3.4 §4 shows how programs are adapted to such limits.

**To remember.** If a program is slow although neither the matrix units nor the main memory are fully utilised, examine the smaller units.

#### A bound with more than two units (research level)

The balance point compares two times, that of the arithmetic and that of the memory transfers. The same reasoning holds for any number of units that operate in parallel. If an operation assigns the work $W_u$ to unit $u$, and this unit has the rate $R_u$, then the time is at least

$$
T \ge \max_u \frac{W_u}{R_u} .
$$

Consider attention with 128 values for each head. Every pair of tokens costs $4 \times 128 = 512$ operations on the matrix units and one exponential. In each clock cycle, a compute unit of the B200 performs 8,192 operations and 16 exponentials. One pair therefore takes 1/16 of a cycle on either unit, and the two are balanced. On an H100, with 4,096 operations per cycle, the matrix units need 1/8 of a cycle, and the exponentials half of that.

> **Calculation.** Clock cycles for one pair of tokens in one compute unit: B200, matrix units: 512 ÷ 8,192 = 1/16, exponentials: 1 ÷ 16 = 1/16; H100, matrix units: 512 ÷ 4,096 = 1/8, exponentials: 1 ÷ 16 = 1/16; 128 × 128 pairs on the B200: 16,384 ÷ 16 = 1,024 cycles

A tile of 128 × 128 pairs has 16,384 of them, and at 1/16 of a cycle for each pair this takes 1,024 cycles, which is the count of the authors of FlashAttention-4 for either unit. The fast memory, a third unit, needs 768 [Zadouri et al. 2026, Section 3.1 Attention forward pass, ‘3.1.1 Feeds and Speeds’]. In the backward pass of training the order changes. The fast memory then takes about 30% longer than the matrix units [Zadouri et al. 2026, Table 3] if each compute unit works alone, and about 5% longer [Zadouri et al. 2026, Table 3] if two of them share a larger tile. The analysis is simplified and omits some units [Zadouri et al. 2026, Section 3.1 Attention forward pass, ‘3.1.1 Feeds and Speeds’].

**To remember.** Estimate the time for each unit. The longest of these times is a lower bound for the work.

Two chips with an unusual balance

Two chips have balance points far outside the range of the seven chips in §3, which is 129 to 313 operations per byte in 16 bits. The balance points of the two are for 8 bits.

**Very low memory bandwidth.** Google’s first TPU, described in 2017, had a peak of 92 trillion operations per second [Jouppi et al. 2017, Abstract] on 8-bit integers but a main-memory bandwidth of only 34 GB/s [Jouppi et al. 2017, 9. Related Work]. That is about 2,700 operations per byte. Of the six applications studied, four were memory-bound [Jouppi et al. 2017, 4. Performance: Rooflines, Response-Time, and Throughput], and only the two networks for images were compute-bound. The authors estimated that four times the memory bandwidth would triple the average performance, while a higher clock frequency would have little effect [Jouppi et al. 2017, 7. Evaluation of Alternative TPU Designs].

> **Calculation.** Balance points of the two chips: First TPU: 92 TOPS ÷ 34 GB/s = 2,700 operations per byte; One tray of LPX: 19.2 PFLOP/s ÷ 2.4 PB/s = 8 operations per byte

**Very high memory bandwidth.** NVIDIA’s Groq 3 LPX keeps its data in fast memory on the chip (SRAM), without HBM. One tray, with 16 chips, has 19.2 PFLOP/s in 8 bits [Inside NVIDIA Groq 3 LPX: The Low-Latency Inference Accelera, Inside the NVIDIA Groq 3 LPX compute tray] and 2.4 PB/s [Inside NVIDIA Groq 3 LPX: The Low-Latency Inference Accelera, Inside the NVIDIA Groq 3 LPX compute tray] (a PB/s is 1,000 TB/s), or about 8 operations per byte. This suits the generation of text, but at the expense of capacity. The fast memory of a whole rack of 256 chips [Inside NVIDIA Groq 3 LPX: The Low-Latency Inference Accelera, Introducing NVIDIA Groq 3 LPX] holds 128 GB [Inside NVIDIA Groq 3 LPX: The Low-Latency Inference Accelera, Introducing NVIDIA Groq 3 LPX], less than two H100, with slower memory beside it. NVIDIA combines it with its Rubin GPUs, which perform another part of the work [Inside NVIDIA Groq 3 LPX: The Low-Latency Inference Accelera, Introducing NVIDIA Groq 3 LPX]. These are the vendor’s own figures.

**To remember.** Choose a chip whose balance point matches the arithmetic intensity of the work.

## 2. Number formats

**In short.** Formats with fewer bits require less memory and less bandwidth, but they also have a smaller range and a lower precision. In 8 and 4 bits, small blocks of numbers therefore share a scale, and the hardware fixes the block size. Memory-bound work gains from the smaller number of bytes on every chip. The gain in arithmetic rate differs between chips, from none at all to more than a factor of four.

The balance points of §1 hold for 16-bit numbers. Halving the bits halves the bytes to load, and on many chips it also raises the arithmetic rate. Two chips can therefore only be compared in the same format. Whether a model retains its quality in fewer bits is treated in Lecture 7.5 for inference, and in Lecture 3.4 for training.

### Range and precision

A computer represents a number in a form similar to scientific notation: a few leading digits and a power that gives the order of magnitude, as in 4.5 × 10³. In a *floating-point number*, one bit holds the sign, some bits hold the power (the *exponent*), and the rest hold the digits (the *mantissa*).

The two fields have different functions. More exponent bits extend the range, so that very large and very small numbers can both be represented. More mantissa bits reduce the spacing between neighbouring numbers, and with it the rounding error.

**An example.** In 8 bits, there are two common ways to divide the seven bits after the sign. The format E4M3 has 4 bits for the exponent and 3 for the mantissa, and its largest number is 448 [Micikevicius et al. 2022, Table 1]. E5M2 moves one bit from the mantissa to the exponent. It reaches 57,344 [Micikevicius et al. 2022, Table 1], but the spacing of its numbers is twice that of E4M3. The authors of the standard recommend the first for weights and activations and the second for gradients [Micikevicius et al. 2022, Section 3 FP8 Binary Interchange Format]. Both are called FP8. The usual 16-bit format, BF16, has 8 exponent bits and therefore rarely overflows, whereas the older FP16 has only 5.

**To remember.** Exponent bits determine the range of a format, and mantissa bits its precision.

All values of a 4-bit number

The 4-bit format E2M1 represents so few numbers that they need a scale. The format has one bit for the sign, two for the exponent, and one for the mantissa. The two exponent bits give four intervals, and the mantissa bit gives two numbers in each.

| Exponent bits | Mantissa bit 0 | Mantissa bit 1 |
|:--------------|---------------:|---------------:|
| 00            |              0 |            0.5 |
| 01            |              1 |            1.5 |
| 10            |              2 |              3 |
| 11            |              4 |              6 |

The first row is an exception to the rule of the others. By the rule it would hold 0.5 and 0.75, and zero could not be represented. Floating-point formats reserve the lowest exponent for zero and evenly spaced values above it, the *subnormal* numbers.

These eight, with either sign, are all the values of the format [NVIDIA et al. 2025b, Section 2 NVFP4 Format]. A weight of 0.003 would be rounded to zero. If all weights are first multiplied by a scale of 1,000, it becomes 3 and is represented exactly. The scale has to be stored, so that the result can be divided by it later.

**To remember.** There are only eight magnitudes, so every tensor has to be scaled before it is stored.

### Shared scales for blocks of numbers

A 4-bit number, in the common format E2M1, can take only eight different magnitudes: 0, 0.5, 1, 1.5, 2, 3, 4, and 6. The weights of a model do not lie in this range, and one weight may be a thousand times larger than another. A single factor for the whole matrix, a *scale*, could map the largest weight to 6, but a weight a thousand times smaller would then be 0.006 and be rounded to zero.

The solution is to use many scales. A small block of neighbouring numbers shares one, chosen to fit the largest number in this block, so that an outlier reduces the precision only within its own block. In the open format MXFP4, 32 numbers share a scale [Rouhani et al. 2023, Table 1]. NVIDIA’s NVFP4 uses blocks of 16 [NVIDIA et al. 2025b, Section 2 NVFP4 Format], so that the scales follow the values more closely.

The block size cannot be chosen freely, because the matrix units apply the scales while they accumulate the products, and they are designed for certain sizes. On Blackwell, these are blocks of 16 or 32 [NVIDIA et al. 2025b, Section 2 NVFP4 Format].

**To remember.** A small block of numbers shares one scale. Choose a format whose block size the hardware supports.

### Gain in speed from a smaller format

Halving the bits does not always double the speed. The gain depends on whether the work is memory-bound or compute-bound.

**Memory-bound work** gains on every chip, because fewer bytes have to be loaded. In the running example, two H100 need 20.9 ms to read the weights once in 16 bits, which is the minimum time per token for one user (see Lecture 1.1 §2). In 8 bits it is 10.4 ms.

> **Calculation.** Reading 70 billion weights on two H100: 16 bits: 140 GB ÷ 6.7 TB/s = 20.9 ms; 8 bits: 70 GB ÷ 6.7 TB/s = 10.4 ms

**Compute-bound work** gains only as much as the matrix units do, and in this respect the chips differ. The table shows the factor by which the stated peak increases. The chips themselves are described in §3.

| Chip                 | From 16 to 8 bits | From 8 to 4 bits |
|:---------------------|------------------:|-----------------:|
| TPU v5p (Google)     |                 1 |    no rate given |
| MI355X (AMD)         |                 2 |                2 |
| GB200 (NVIDIA)       |                 2 |                2 |
| Trainium3 (Amazon)   |                 4 |                1 |
| Maia 200 (Microsoft) |                 4 |                2 |
| Rubin (NVIDIA)       |               4.4 |                2 |

The factor can differ between two chips of one vendor. From 8 to 4 bits, NVIDIA’s GB200 gains a factor of two and its GB300 a factor of three [NVIDIA et al. 2025b, Section 2 NVFP4 Format]. On the TPU v5p, 8 bits do not increase the arithmetic rate, because both peaks are the same [Google Cloud, TPU7x documentation, System architecture]. Trainium3 has one rate for 8 and 4 bits [Trainium3 Architecture Guide for NKI, Tensor Engine], so 4 bits save memory but no time in the matrix units.

> **Calculation.** Stated peaks in each format, in TFLOP/s: TPU v5p: 459 and 459; MI355X: 2,500, 5,000, and 10,100; GB200, one GPU: 2,500, 5,000, and 10,000; Trainium3: 632, 2,520, and 2,520, so 4; Maia 200: 1,263, 5,050, and 10,100; Rubin: 4,000, 17,500, and 35,000, so 4.4 and 2; GB300: 2 and 6 times the 16-bit rate in 8 and 4 bits, so 3

**To remember.** Fewer bytes accelerate memory-bound work on every chip. For compute-bound work, look up how much the peak of the chip increases in the smaller format.

## 3. Accelerators compared

**In short.** The balance point differs from chip to chip. In 16 bits, the seven chips compared here require between 129 and 313 operations for each byte from the main memory. A high balance point means that more kinds of work are memory-bound on a chip, not that the chip is slow. Over twenty years arithmetic has grown much faster than memory bandwidth. Before any question of speed, the model has to fit into memory.

A comparison of chips requires the two rates of §1, each in the same format (§2), and the memory capacity. They show for which kind of work a chip is suited, and whether a model fits on it at all.

### Arithmetic, memory, and balance of seven chips

The table lists chips from five vendors. All rates are peaks. The last column divides the 16-bit rate by the bandwidth of the main memory.

| Chip                            | 16 bits, TFLOP/s | 8 bits, TFLOP/s | Main memory, GB | Bandwidth, TB/s | Balance in 16 bits |
|:--------------------------------|-----------------:|----------------:|----------------:|----------------:|-------------------:|
| H100 (NVIDIA)                   |              989 |           1,979 |              80 |            3.35 |                295 |
| GB200, one of two GPUs (NVIDIA) |            2,500 |           5,000 |             192 |               8 |                313 |
| Rubin (NVIDIA)                  |            4,000 |          17,500 |             288 |            19.2 |                208 |
| TPU7x (Google)                  |            2,307 |           4,614 |             206 |            7.38 |                313 |
| MI355X (AMD)                    |            2,500 |           5,000 |             288 |               8 |                313 |
| Trainium3 (Amazon)              |              632 |           2,520 |             144 |             4.9 |                129 |
| Maia 200 (Microsoft)            |            1,263 |           5,050 |             216 |               7 |                180 |

The values are the vendors’ own, apart from the two rates and the bandwidth of the H100, which are taken from two papers. The box below names the sources.

**The balance point has to be looked up.** In 16 bits it ranges from 129 to 313. Four of the chips are close to 300, but this cannot be generalised. Trainium3 requires less than half as many operations per byte, and Google’s older TPU v6e, in the box, requires 560. In 8 bits the order changes. There Rubin has the highest value in the table, 911, because its 8-bit rate is more than four times its 16-bit rate.

> **Calculation.** Balance points: 16 bits: 989 ÷ 3.35 = 295, 2,500 ÷ 8 = 313, 4,000 ÷ 19.2 = 208, 2,307 ÷ 7.38 = 313, 632 ÷ 4.9 = 129, 1,263 ÷ 7 = 180, TPU v6e 918 ÷ 1.638 = 560; 8 bits: 1,979 ÷ 3.35 = 591, 5,000 ÷ 8 = 625, 17,500 ÷ 19.2 = 911, 4,614 ÷ 7.38 = 625, 2,520 ÷ 4.9 = 514, 5,050 ÷ 7 = 721

**A higher balance point does not mean a slower chip.** Consider work with an intensity of 200 operations per byte in 16 bits. It is compute-bound on Trainium3, which reaches its peak of 632 TFLOP/s. On a GPU of the GB200 it is memory-bound, and yet this GPU reaches 1,600. The balance point identifies the limiting component, whereas the speed depends on the two rates themselves.

> **Calculation.** The same work on two chips: Trainium3: 129 is less than 200, so the peak of 632 TFLOP/s; GB200: 200 operations per byte × 8 TB/s = 1,600 TFLOP/s

**To remember.** Look up the balance point for each chip and each format. A higher one does not mean a slower chip.

Ten accelerators, with sources and dates

The table contains the seven chips above and three more, with their sources. Rates are in TFLOP/s and dense, unless a note states otherwise. The last column gives the balance point in 16 and in 8 bits. A dash means that the document gives no value.

| Accelerator, document, and date                                                                                      |                                                                                                            16 bits |                                                                                                                     8 bits |                                                                                                               4 bits | Main memory                                                                                                                 |                                                                                TB/s |   Balance |
|:---------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------:|---------------------------------------------------------------------------------------------------------------------------:|---------------------------------------------------------------------------------------------------------------------:|:----------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------:|----------:|
| H100, papers of 2024 and 2025 (Shah et al. 2024) (Ambati and Diep 2025)                                              | 989 [Shah et al. 2024, Section 3.1 Producer-Consumer asynchrony through warp-specialization and pingpong schedul…] |                                                                             1,979 [Ambati and Diep 2025, AMD Architecture] |                                                                                                                    – | 80 GB [Shah et al. 2024, Table 1]                                                                                           |                                                                                3.35 | 295 / 591 |
| GB200 with two GPUs, NVIDIA brief, 2024 (NVIDIA 2024, Blackwell technical brief)                                     |                             5,000 [NVIDIA 2024, Blackwell technical brief, NVIDIA GB200 Superchip and GB200 NVL72] |                                                                                                                     10,000 |                                                                                                               20,000 | 384 GB [NVIDIA 2024, Blackwell technical brief, NVIDIA GB200 Superchip and GB200 NVL72]                                     | 16 [NVIDIA 2024, Blackwell technical brief, NVIDIA GB200 Superchip and GB200 NVL72] | 313 / 625 |
| MI355X, AMD product page, 2025 (AMD 2025, MI355X product page)                                                       |                                                                          2,500 [AMD 2025, MI355X product page, ¶1] |                                                                                  5,000 [AMD 2025, MI355X product page, ¶1] |                                                                           10,100 [AMD 2025, MI355X product page, ¶1] | 288 GB [AMD 2025, MI355X product page, ¶1]                                                                                  |                                               8 [AMD 2025, MI355X product page, ¶1] | 313 / 625 |
| TPU7x, Google documentation, no date (Google Cloud, TPU7x documentation)                                             |                                                     2,307 [Google Cloud, TPU7x documentation, System architecture] |                                                                                                                      4,614 |                                                                                                                    – | 192 GiB                                                                                                                     |                       7.38 [Google Cloud, TPU7x documentation, System architecture] | 313 / 625 |
| TPU v6e, same document (Google Cloud, TPU7x documentation)                                                           |                                                                                                                918 |                                                                                                                        918 |                                                                                                                    – | 32 GiB                                                                                                                      |                                                                               1.638 | 560 / 560 |
| TPU v5p, same document (Google Cloud, TPU7x documentation)                                                           |                                                                                                                459 |                                                                                                                        459 |                                                                                                                    – | 95 GiB                                                                                                                      |                                                                               2.765 | 166 / 166 |
| Rubin, NVIDIA product page, read in December 2026 (NVIDIA Vera Rubin NVL72)                                          |                                                     4,000 [NVIDIA Vera Rubin NVL72, NVIDIA Vera Rubin NVL72 Specs] |                                                            17,500 [NVIDIA Vera Rubin NVL72, NVIDIA Vera Rubin NVL72 Specs] |                                                                                                               35,000 | 288 GB [NVIDIA Vera Rubin NVL72, NVIDIA Vera Rubin NVL72 Specs]                                                             |                                                                                19.2 | 208 / 911 |
| Maia 200, Microsoft post, 2026 (Deep dive into the Maia 200 architecture)                                            |                                                                                                              1,263 |                                                                                                                      5,050 | 10,100 [Deep dive into the Maia 200 architecture, Maia 200 Purpose‑Built for Price-Performance Inference Leadership] | 216 GB [Deep dive into the Maia 200 architecture, Maia 200 Purpose‑Built for Price-Performance Inference Leadership]        |                                                                                   7 | 180 / 721 |
| MI455X, AMD page, 2026 (AMD 2026, MI400 series page)                                                                 |                                                                                                                  – |                                                                                                                     20,000 |                         40,000 [AMD 2026, MI400 series page, Frequently Asked Questions, ‘AMD Instinct MI455X GPUs’] | 432 GB [AMD 2026, MI400 series page, Leadership Performance, ‘Advanced GPU Packaging Enables Next-Gen AI Scaling’]          |                                                                                23.3 |   – / 858 |
| Trainium3, Amazon announcement, 2025, and guide (AWS 2025, Trn3 announcement) (Trainium3 Architecture Guide for NKI) |                                       632, eight units of 79 [Trainium3 Architecture Guide for NKI, Tensor Engine] | 2,520 [AWS 2025, Trn3 announcement, Announcing Amazon EC2 Trn3 UltraServers for faster, lower-cost generative AI training] |                                                                                                                2,520 | 144 GB [AWS 2025, Trn3 announcement, Announcing Amazon EC2 Trn3 UltraServers for faster, lower-cost generative AI training] |                                                                                 4.9 | 129 / 514 |

Google specifies memory in GiB. In the decimal gigabytes of the table above, the 192 GiB of the TPU7x are 206 GB. For the H100, one paper writes 80 GiB and NVIDIA 80 GB. We use NVIDIA’s value.

- *Preliminary values.* NVIDIA marks the GB200 brief as preliminary [NVIDIA 2024, Blackwell technical brief, NVIDIA GB200 Superchip and GB200 NVL72]. In its text, read in December 2026, AMD announced large deliveries of racks with the MI455X for the second half of 2026 [AMD 2026, MI400 series page, Frequently Asked Questions, ‘AMD Helios Rackscale Solution’].
- *Sparsity.* The documents on the Maia 200 and the MI455X do not state whether their rates assume sparsity. For Trainium3, the width of the unit for dense input and its clock frequency, both in Amazon’s guide, reproduce the stated 8-bit rate without sparsity. [Calculation: The 8-bit rate of Trainium3: One compute unit: 512 × 128 cells × 2 operations × 2.4 GHz = 315 TFLOP/s; Eight of them: 2,517]
- *Derived values.* Microsoft gives the 4-bit rate of the Maia 200 and states that it is twice the 8-bit rate and eight times the 16-bit rate [Deep dive into the Maia 200 architecture, Optimized Tensor Core for Narrow Precision Data Types]. The other two are derived from this.
- *Memory of the GB200.* NVIDIA’s 192 GB for each GPU are given as “up to”.
- *Two values from one vendor.* Another NVIDIA page gives Rubin up to 22 TB/s [Inside NVIDIA Rubin GPU Architecture: Powering the Era of Ag, How does Rubin GPU architecture support agentic workloads?]. The balance point would then be 182.

**To remember.** Record the format, the conditions, and the date of every rate before comparing it.

### Growth of arithmetic and memory over twenty years

Work is often memory-bound because the two rates have grown at different speeds. Gholami and co-authors compared servers over about twenty years. The peak arithmetic rate of the hardware increased by a factor of about 60,000, and the bandwidth of its memory by a factor of about 100 [Gholami et al. 2024, I Introduction]. The bandwidth of the links between chips increased least, by a factor of about 30 (Gholami et al. 2024).

The same trend is visible within one family of chips. From Google’s TPU v2 of 2017 to the TPU7x of 2025, the 16-bit rate increased from 46 to 2,307 TFLOP/s [Jouppi et al. 2026, Improved Scale Over Time], and the balance point from 66 to about 310 operations per byte. The increase was not steady. Between the TPU v4 and the TPU v5p the memory bandwidth grew faster than the arithmetic, and the balance point fell. The TPU v6e in the box, with 560, lies far above both.

> **Calculation.** Balance points of Google’s chips: TPU v2: 46 ÷ 0.7 = 66; TPU v4: 275 ÷ 1.2 = 229; TPU v5p: 459 ÷ 2.765 = 166; TPU7x: 2,307 ÷ 7.38 = 313, or 316 with the 7.3 TB/s of the paper

**To remember.** Arithmetic has grown much faster than memory bandwidth, and bandwidth between chips has grown least. On a newer chip, estimate again which component limits the work.

### Memory capacity

A chip with sufficient speed can still have too little memory. Lecture 1.1 §3 shows what has to fit.

For inference, the 140 GB of weights must fit, together with the KV caches. This requires two H100, but only one GB200 GPU, TPU7x, MI355X, Rubin, or Maia 200. A single Trainium3 could hold the weights with 4 GB to spare, which leaves no useful capacity for KV caches.

For training, Lecture 1.1 estimates 16 H100, in two servers. This covers the training state of 1.12 TB and the activations of one sequence, a further 91 GB. With 288 GB on each chip, five are sufficient by the same estimate. These are minimum numbers. To complete a run in an acceptable time, many more are usually required.

> **Calculation.** Chips for the running example: Weights: 140 ÷ 80 = 1.75, so 2 H100, and 144 − 140 = 4 GB left on Trainium3; Training: (1,120 + 91) ÷ 80 = 15.1, so 16 H100; (1,120 + 91) ÷ 288 = 4.2, so 5 chips

**To remember.** Check first whether the model fits. The memory capacity determines the minimum number of chips, and with it how much data has to be transferred between them.

## 4. Links between accelerators

**In short.** Groups of accelerators are connected by fast links, within a server of 8 GPUs, a rack of 72, or a larger system. The groups are connected by a data-centre network, whose bandwidth for each GPU is 4 to 18 times lower in the GPU systems compared here. Host memory and storage have a larger capacity but a lower bandwidth. The time for a transfer is its bytes divided by the bandwidth of the path.

A model that does not fit on one chip is partitioned, and so is work that one chip would not complete in time. The chips then have to communicate. The bandwidths of the paths into a chip differ by a factor of up to about 900.

### From one chip to a cluster

A GPU may require data that are not in its own memory. They can be located in four places.

- **Another GPU of the server.** Fast links connect the eight GPUs directly.
- **A GPU in another server.** The path passes through a network card, one or more switches, and the network card of the other server. A switch is a device that forwards data to the correct receiver (§5).
- **Host memory.** The *host* is the server around the GPUs, with its CPUs and their own memory.
- **Storage.** The disks of the server retain data when the power is off.

**A worked example.** The running example is divided over two H100, and each needs 70 GB of weights. How long does the transfer take? From its own memory, at 3,350 GB/s, a GPU reads them in 21 ms. From another GPU of the server, at 450 GB/s, the transfer takes 156 ms, and from another server, at 50 GB/s, it takes 1.4 seconds. These are lower bounds, because the rates are taken from data sheets. §6 gives measured ones.

> **Calculation.** Time for 70 GB: Own memory: 70 ÷ 3,350 = 21 ms; Another GPU of the server: 70 ÷ 450 = 156 ms; Another server: 70 ÷ 50 = 1.4 s

A short path does not always have a high bandwidth. In the server of Figure 3, the host is the nearest neighbour of the GPU, and yet the path to its memory is slower than that to another server.

**Figure 3.** The farther the data are located from the GPU, the longer the transfer usually takes. The 70 GB of weights that one of two H100 holds arrive in 21 ms from its own memory, and in 1.4 seconds from another server. *Try:* change to the measured rates, then to a rack of 72 GPUs, and identify the paths that become faster. *Simplified:* every path is used by one transfer, in one direction, and the latency is omitted. The path to the host memory is that of one server at Amazon, and other servers have faster ones. For the disks only a measured rate is available, divided evenly over the eight GPUs. In the rack, two GPUs share the path to a host, and each is assigned half.

**To remember.** Outside the chip, capacity increases and bandwidth decreases. Estimate the time for a transfer as its bytes divided by the bandwidth of the path that it actually takes.

### Links inside a server or rack

A limited number of accelerators can be connected by dedicated fast links. Such a group is called a scale-up domain, or here simply the *fast domain*. It is characterised by two numbers: the bandwidth of each chip, and the number of chips.

**A server with eight GPUs.** In an H100 server, the links are called NVLink, and switches connect them. Each GPU can send 450 GB/s and receive at the same rate simultaneously [How to Scale Your Model, Ch. 12, ¶43].

**A rack with 72 GPUs.** In NVIDIA’s GB200 NVL72, the links extend beyond the server and connect all GPUs of a rack. Each GPU can send 900 GB/s [NVIDIA 2024, Blackwell technical brief, Fifth-Generation NVLink and NVLink Switch]. AMD has also announced a design with 72 GPUs in a rack [AMD 2026, MI400 series page, Frequently Asked Questions, ‘AMD Helios Rackscale Solution’].

**Thousands of chips in a grid.** Google connects each TPU7x to its six nearest neighbours, with 100 GB/s in each direction on each link. In this way up to 9,216 chips [Google Cloud, TPU7x documentation, Supported configurations] form one system. The domain is very large, but a chip reaches distant ones only through others, so the full bandwidth is not available between every pair (§5).

**To remember.** Identify how many chips the fast domain contains, from 8 GPUs to thousands. In a large grid, only neighbours can communicate at the full rate of a link.

### The network between servers

Training runs use hundreds or thousands of GPUs, far more than one fast domain usually contains. The domains are connected by the *scale-out* network, which resembles that of any data centre, with cables, switches, and network cards. In large training clusters each GPU usually has a card of its own, as in one of Meta’s [Gangidi et al. 2024, Section 3.1 Training Node]. The cards write directly into the memory of the other GPU, without a copy through the host, a method called RDMA (remote direct memory access).

A common card has a bandwidth of 400 Gb/s, or 50 GB/s. For an H100, with 450 GB/s inside the server, the bandwidth outside the server is lower by a factor of nine. The table compares this ratio in four GPU systems. The H800 in its first row is a variant of the H100 with slower links between the GPUs, which §7 examines.

| System              | Inside the domain, GB/s | To other domains, GB/s | Ratio |
|:--------------------|------------------------:|-----------------------:|------:|
| H800 server, 8 GPUs |                     200 |                     50 |     4 |
| H100 server, 8 GPUs |                     450 |                     50 |     9 |
| GB200 rack, 72 GPUs |                     900 |                     50 |    18 |
| Rubin rack, 72 GPUs |                   1,500 |                    225 |   6.7 |

All values are for one GPU and one direction. The box below gives the sources.

> **Calculation.** Ratios: H800: 200 ÷ 50 = 4; H100: 450 ÷ 50 = 9; GB200: 3,600 GB/s for the rack ÷ 72 GPUs = 50 GB/s, 900 ÷ 50 = 18; Rubin: 3 TB/s ÷ 2 = 1,500, 0.45 TB/s ÷ 2 = 225, 1,500 ÷ 225 = 6.7

A high ratio is not a disadvantage in itself. The GB200 has the highest because its links inside the domain are fast. However, a high ratio increases the relative cost of any communication that crosses the network instead of remaining inside the domain.

**To remember.** Keep frequent communication inside the fast domain. In the GPU systems compared, the network has 4 to 18 times less bandwidth for each GPU than the links inside.

Bandwidths of the paths in six systems

The table gives the bandwidths in six systems, for one chip and one direction, in GB/s. Where a document states the sum of both directions, it was halved.

| System                                                             | Main memory |                                                                                                                         Inside the domain | Chips in the domain |                                                                                               Network |
|:-------------------------------------------------------------------|------------:|------------------------------------------------------------------------------------------------------------------------------------------:|--------------------:|------------------------------------------------------------------------------------------------------:|
| H800 server (Zhao et al. 2025a)                                    |   not given |                                                    200, about 160 reached [Zhao et al. 2025a, 4.3. Model Co-Design: Node-Limited Routing] |                   8 |                  50, about 40 reached [Zhao et al. 2025a, 4.3. Model Co-Design: Node-Limited Routing] |
| H100 server (How to Scale Your Model, Ch. 12)                      |       3,350 |                                                                                                 450 [How to Scale Your Model, Ch. 12, t7] |                   8 |                                                                                                    50 |
| GB200 rack (How to Scale Your Model, Ch. 12)                       |       8,000 |                                                                                                 900 [How to Scale Your Model, Ch. 12, t7] |                  72 |                                              50, from 3,600 for the rack in NVIDIA’s reference design |
| Rubin rack, product page (NVIDIA Vera Rubin NVL72)                 |      19,200 |                                                                            1,500 [NVIDIA Vera Rubin NVL72, NVIDIA Vera Rubin NVL72 Specs] |                  72 |                                          225 [NVIDIA Vera Rubin NVL72, NVIDIA Vera Rubin NVL72 Specs] |
| Rubin rack, technical post (NVIDIA 2026, Vera Rubin platform post) |           – | 1,800 [NVIDIA 2026, Vera Rubin platform post, Rubin GPU: Execution engine for transformer-era AI, ‘Scale-up interconnect—built for comm…] |                  72 | 200 [NVIDIA 2026, Vera Rubin platform post, ConnectX-9: Pushing the limits of AI scale-out bandwidth] |
| MI355X server (AMD 2025, CDNA 4 whitepaper)                        |       8,000 |                                            504, over seven links of 72 [AMD 2025, CDNA 4 whitepaper, COMMUNICATION, SCALING, AND SYSTEMS] |                   8 |                                                                                             not given |
| TPU7x system (Google Cloud, TPU7x documentation)                   |       7,380 |                                                  600, over six links of 100 [Google Cloud, TPU7x documentation, Supported configurations] |               9,216 |                                                                                                  12.5 |

Three rows require care.

- *MI355X.* The eight GPUs are connected to each other without a switch. A GPU reaches 504 GB/s only when it sends to all seven others simultaneously, and a single partner receives 72.
- *TPU7x.* The 600 GB/s are the sum of the links to six neighbours. A distant chip cannot be reached at this rate. Google does not state whether the 100 Gb/s of the network count one direction or both. We interpret them as one.
- *Rubin.* Two documents of the same vendor give different values, and the table in the text uses the product page. This page does not state whether its 3 TB/s for the links count both directions. We assume that they do, because the other document states it for its 3.6 TB/s.

Other systems have domains of other sizes. Amazon connects up to 144 Trainium3 chips [AWS, Trn3 UltraServers page, Why Amazon EC2 Trn3 UltraServers?], and Huawei’s CloudMatrix384 connects 384 of its processors [Zuo et al. 2025, 3.2. CloudMatrix384 Overview: A Fully Peer-to-Peer Hardware Architecture].

**To remember.** Do not compare the summed bandwidth of a TPU’s links to its neighbours with the bandwidth through a switch, because only the latter is available between any two chips.

### Host and storage

The host memory is larger than that of a GPU, so it can hold what does not fit there. The limit is the bandwidth of the path between the two, a connection called PCIe. The interface of the H100 allows 64 GB/s in each direction [NVIDIA 2022, Hopper architecture post, PCIe Gen 5], a fiftieth of the bandwidth of its main memory. A server can provide less. In the one of Figure 3, the data first cross a slower link between the CPU and a switch, with 15.75 GB/s [Hugging Face, Smol Training Playbook, Outside a GPU: How GPUs Talk to the World, ‘CPU-to-GPU Communication’]. This link, and not the interface of the GPU, is the bottleneck. Lecture 7.3 §7 calculates what such a path means for a model whose weights lie partly in the host memory.

Storage is slower again. In the same server, eight fast disks together reached a throughput of about 29 GB/s [Hugging Face, Smol Training Playbook, We can see 4 such EFA devices per each PCIe switch, ‘GPU-to-Storage Communication’] to or from the host memory. The source does not state whether data were read or written. Divided evenly over eight GPUs, this is 3.6 GB/s for each (Hugging Face, Smol Training Playbook).

> **Calculation.** Storage in decimal units: 26.59 GiB/s × 1.074 = 28.6 GB/s, ÷ 8 GPUs = 3.6

Data that are needed one second later can be loaded during this second, while the GPU continues to compute. A checkpoint can be copied to the host memory quickly and written to disk later (see Lecture 5.2 §3).

**To remember.** Host memory and storage have a large capacity but a low bandwidth. Load data from them before they are needed.

## 5. Network topology

**In short.** Chips can be connected through switches or in a grid in which each chip has links only to its neighbours. Through a switch, any pair can use the full bandwidth. In a grid, distant pairs share links with other traffic, but a grid scales to thousands of chips without large switches. Large networks often provide less bandwidth between groups of servers than within them, so the placement of a job matters.

The bandwidth of a chip determines how fast it can send, but not how fast the data arrive, because on their route they may share links with other traffic. This depends on the *topology* of the network, the plan of its connections.

### Switches and grids

There are two basic ways to connect many chips.

**A switch** is a device with many ports that forwards incoming data to the port of the receiver. Every chip is linked only to the switch. If the switch has sufficient capacity, each chip can send at its full bandwidth to any other, whichever pairs communicate. The H100 server and the rack of 72 GPUs are built this way. For the programmer all partners are equivalent. The disadvantage is the hardware: switches add cost and power, and each has a limited number of ports, so that larger networks need several layers of switches. A common topology for these is the fat tree.

**A grid** connects each chip directly to its neighbours, in three dimensions to six of them. If the ends of each row are connected as well, the grid is called a torus. Google’s TPUs are connected this way, the TPU v2 and v3 in two dimensions and the large ones since the TPU v4 in three [Jouppi et al. 2026, Improved Scale Over Time]. The number of links for each chip is independent of the size of the grid, so that it can scale to thousands of chips. Communication between distant pairs is at a disadvantage, because their data have to pass through every chip on the route [How to Scale Your Model, Ch. 12, ¶40] and share each link with other traffic.

**An example.** Consider 16 chips in a two-dimensional grid of 4 × 4, with equal links. Data from one corner to the opposite one cross six links. Now two more pairs, whose routes overlap with this one, start to send. All three transfers need the same links for a part of the route, and each receives a third of the bandwidth. Through a switch, the same three transfers would share no link, and each would run at the full rate (Figure 4).

The effect depends on the communication pattern of the program. In a ring (see Lecture 1.1 §4), each chip sends its data only to the next one, and a grid is as fast as a switch. In an all-to-all, in which every chip sends to every other one, as in mixture-of-experts models, the grid is at a disadvantage.

**Figure 4.** The same sixteen chips, connected by a switch and in a grid. Three transfers whose routes overlap retain their full rate through the switch. In the grid the three share the same links, and each receives a third. The width of a coloured band represents the rate of its transfer. *Try:* change to transfers between neighbours, where the grid is as fast as the switch. *Simplified:* this is our own model. Every transfer in the grid is routed along the row first. The grids of the TPU v5p and the TPU7x have three dimensions, and larger parts of them have links around the edge.

**To remember.** Through a switch, every pair of chips can use the full bandwidth. In a grid, distant pairs share links, so place chips that communicate often next to each other.

Bandwidth of an all-to-all in a grid

If all chips of a grid send to all others simultaneously, the bandwidth available to each is low. It can be estimated from the bisection bandwidth: divide the grid into two halves and count the data that have to cross the cut.

Consider a torus with $q$ chips on each side, $q^{3}$ in all. Each chip sends $M$ bytes, distributed evenly over all chips. Half of the chips lie on each side of the cut, and half of the data they send goes to the other side. In each direction, $q^{3} M/4$ bytes have to cross.

A torus has $q^{2}$ rows perpendicular to the cut. Each row is closed to a ring, so the cut intersects it in two places, and it severs $2q^{2}$ links. On the TPU7x, each link has 100 GB/s in one direction. The all-to-all therefore takes at least

$$
\frac{q^{3} M / 4}{2 q^{2} \times 100\ \text{GB/s}} = \frac{q M}{800\ \text{GB/s}} ,
$$

and each chip sends at most $800/q$ GB/s. For 4 × 4 × 4 chips this is 200 GB/s, for 8 × 8 × 8 it is 100, and for 16 × 16 × 16 only 50, although the links of each chip provide 600 in total.

> **Calculation.** Highest rate for each chip: q = 4: 800 ÷ 4 = 200 GB/s; q = 8: 800 ÷ 8 = 100 GB/s; q = 16: 800 ÷ 16 = 50 GB/s; Links of one chip: 6 × 100 = 600 GB/s

The shape matters too. A long and narrow part of the grid has fewer links across its middle than a cube with the same number of chips. According to the authors of the paper on the TPU v4, users can select the topology [Jouppi et al. 2023, Section 2.7 Tailoring OCS Topology to Improve Performance] that suits their program.

**To remember.** In an all-to-all, the bandwidth for each chip decreases as the grid grows, because the number of links across the middle increases more slowly than the number of chips.

### Shared capacity between groups

A cluster with thousands of GPUs has several layers of switches. To provide every pair of servers with its full bandwidth, the upper layers would need the combined bandwidth of all servers. That is expensive, and seldom required. In many networks the upper layers therefore have a lower capacity, which is called oversubscription.

**An example.** Meta trained Llama 3 on up to 16,000 GPUs [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.1 Training Infrastructure’] of a cluster of about 24,000, in eight groups. Between the groups, the network had only a seventh of its full capacity [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.1 Training Infrastructure’]. A GPU with a card of 50 GB/s would retain about 7, if all sent to other groups simultaneously. Meta’s job scheduler therefore took the network topology into account and aimed to minimise traffic between the groups [Grattafiori et al. 2024, Section 3.3 Infrastructure, Scaling, and Efficiency, ‘3.3.1 Training Infrastructure’].

> **Calculation.** Bandwidth between the groups: 50 GB/s ÷ 7 = 7 GB/s for each GPU

The placement of a job can matter even within a group. In another of Meta’s networks, some jobs had been allocated only parts of racks. At that time the location of the receiver determined the route of the data. A few links were then congested, and the training performance degraded by up to more than 30% [Gangidi et al. 2024, Section 4.1 ECMP and Path Pinning].

**To remember.** Networks are often oversubscribed between groups of servers, so check which machines are allocated to a job.

### Size of the domain and failures

There are two reasons not to connect a whole cluster with fast links. The first is cost, since every further layer of switches adds hardware and power. The second is failures. In a rack of 72 GPUs that operate as one system, a faulty switch or server can interrupt work on all 72, whereas in a server of eight, the same fault affects eight. Google’s large TPU systems reduce this problem. Between blocks of 64 chips the links of the grid pass through optical circuit switches. These do not inspect the data but only configure the connections before a job starts, and they can route the links around a failed part [Jouppi et al. 2023, Section 2.3 OCS Availability Benefits]. Lecture 5.1 compares how far a fault propagates in such systems (§5).

**To remember.** A larger domain accelerates communication, but it costs more and increases the number of chips that one fault can affect.

Other designs and open standards

Two network designs and two open standards show alternatives to the systems above.

**A network without its top layer.** In the training runs of one study, more than 99% of all pairs of GPUs exchanged no data [Wang et al. 2023a, III-A Traffic Pattern of MegatronLM]. The authors connect only the GPUs that have the same position in their servers, and route all other traffic through the fast links inside a server. By their calculation, training is as fast as before, and the network cost is reduced by 38 to 77% [Wang et al. 2023a, Abstract]. An all-to-all between all GPUs takes 8.2 to 11.2% longer [Wang et al. 2023a, Abstract].

**Switching inside the plug.** InfiniteHBD places a small optical switch in the plug of each cable, so that a ring of GPUs can bypass a failed server. In a simulation with recorded faults from a cluster of about 3,000 GPUs, 0.53% of the GPUs could not be used, because too few healthy ones were left to complete a group, against 10.04% in racks of 72 and 7.56% in a TPU v4 system [Shou et al. 2025, 1. Introduction]. A group had 32 GPUs here. The authors evaluated their own design.

**Open standards.** NVLink is proprietary to one vendor. Two groups of companies develop standards that all can implement: UALink for links between accelerators [Wikipedia, UALink, UALink], and Ultra Ethernet for the network [TechPowerUp 2025, UEC 1.0 release, Ultra Ethernet Consortium Announces the Release of UEC Specification 1.0]. We found no independent measurement of hardware with UALink.

**To remember.** A network can cost less if it connects only the chips that exchange data. Examine the communication pattern of the programs first.

## 6. Stated and measured rates

**In short.** Large transfers and large matrix products usually remain below the stated rate, by a tenth to a third in most of the tests we read, and by half or more in some. The share reached depends on the chip, the path, the size of the transfer, and the software. When a program remains far below the rates that others measured, there is usually a cause that can be identified.

A plan requires an estimate of the share of a stated rate that a real program reaches. A share far below the usual one can also indicate a fault or a wrong configuration.

### Bandwidth of one server, measured

A team at Hugging Face measured the bandwidth of every path of the server on which it trained a model, a machine rented from Amazon with eight H100 GPUs. Each GPU has four network cards there, with a combined 50 GB/s. The table shows the results for large transfers.

| Path                                      | Stated, GB/s |                                                                                                                            Measured, GB/s |     Share |
|:------------------------------------------|-------------:|------------------------------------------------------------------------------------------------------------------------------------------:|----------:|
| Main memory of a GPU, reading and writing |        3,350 |  3,038 [Hugging Face, Smol Training Playbook, Once profiling is complete, open the results in the Nsight Compute GUI to view the Memory…] |       91% |
| Between two GPUs, one direction           |          450 |                                            365 [Hugging Face, Smol Training Playbook, We can see 4 such EFA devices per each PCIe switch] |       81% |
| Network cards, 2 to 4 servers             |           50 | 42 to 43 [Hugging Face, Smol Training Playbook, We can see 4 such EFA devices per each PCIe switch, ‘GPU-to-GPU Internode Communication’] | 84 to 86% |
| Host memory to a GPU                      |        15.75 |                        14.2 [Hugging Face, Smol Training Playbook, Outside a GPU: How GPUs Talk to the World, ‘CPU-to-GPU Communication’] |       90% |

All values are taken from the same report (Hugging Face, Smol Training Playbook), and the shares are our calculation. At these rates, the 70 GB of §4 take 0.19 seconds from another GPU and 1.7 seconds from another server.

> **Calculation.** Shares of the stated rate: (1,519 + 1,519) ÷ 3,350 = 91%; 365 ÷ 450 = 81%; 42 ÷ 50 = 84%, 43 ÷ 50 = 86%; 14.2 ÷ 15.75 = 90%

> **Calculation.** Time for 70 GB at measured rates: Another GPU of the server: 70 ÷ 365 = 0.19 s; Another server: 70 ÷ 42 = 1.7 s

**The rate depends on the size of the transfer.** The authors of *How to Scale Your Model* measured an all-reduce, in which the eight GPUs of a server sum their data. For very large buffers each GPU reached about 370 GB/s [How to Scale Your Model, Ch. 12, ¶85], and for 58 MB only about 150 [How to Scale Your Model, Ch. 12, ¶86]. On the server of Hugging Face the same operation reached 480 [Hugging Face, Smol Training Playbook, We can see 4 such EFA devices per each PCIe switch], more than the 450 that a GPU can send, because the switches there performed a part of the summation. For estimates between the GPUs of an H100 server, assume about 370 GB/s for buffers of about 10 GB, and about 150 for buffers near 60 MB. The step in Lecture 1.1 §5 sends buffers of 67 MB, and therefore uses 150.

**To remember.** Use a bandwidth that was measured with transfers of the same size and on the same kind of path.

### Measurements of other chips

Other chips and servers reach other shares. The next table gives low and high shares from three studies, with the case behind each.

| What was measured                      | Low share of the stated rate                                      | High share                                                                              |
|:---------------------------------------|:------------------------------------------------------------------|:----------------------------------------------------------------------------------------|
| Large matrix products                  | 45% on average, MI300X (AMD) [Ambati and Diep 2025, 2.2. Results] | 93%, H100 and B200 (NVIDIA) [Ambati and Diep 2025, 2.2. Results]                        |
| Main memory                            | 81%, MI300X (AMD) [Ambati and Diep 2025, 3.3. Results]            | 91%, H100                                                                               |
| Links inside a server, large transfers | 70%, eight MI300X together [Ambati and Diep 2025, 4.2. Results]   | 87%, B200 [Li et al. 2026n, G.4 Additional microarchitectural coverage]                 |
| Network card                           | 42%, H100, five or more servers                                   | 98%, two servers with B200, without a communication library [Li et al. 2026n, Table 56] |

The values for the MI300X are from a study whose authors work at Celestial AI (Ambati and Diep 2025), and those for the B200 from the study used in §1 (Li et al. 2026n). For the main memory and the links, 80% is a reasonable first estimate, whereas the matrix products and the network of the table vary by a factor of about two, and products in 8 bits by more. The MI300X reached at most about 50% [Ambati and Diep 2025, 2.2. Results] with large matrices. On the H100, BF16 products with the shapes of a real model reached 72 to 77% [Hugging Face, Smol Training Playbook, Inside a GPU: Internal Architecture, ‘Compute Units and FLOPs’], well below the 93% of the table. In 8 bits, the software alone made a large difference. For one shape, a layer of NVIDIA’s library Transformer Engine reached 547 TFLOP/s, or 28%, and a bare product up to 1,366 [Hugging Face, Smol Training Playbook, Inside a GPU: Internal Architecture, ‘Compute Units and FLOPs’], or 69%. For such products, use a measurement of the same chip with the same software. For the links of Google’s TPU v5p, *How to Scale Your Model* shows measurements only in a figure. Its text states that TPUs reach their peak bandwidth with much smaller messages [How to Scale Your Model, Ch. 12, ¶86] than an H100 server. For the chips of Amazon and Microsoft we found no measurement of this kind.

> **Calculation.** Shares of the table and the text: H100 in 8 bits: 547 ÷ 1,979 = 28%, 1,366 ÷ 1,979 = 69%; B200, one direction: 779 ÷ 900 = 87%; Network with five or more servers: 21 ÷ 50 = 42%

**To remember.** As a first estimate, assume 80% of the stated rate for the main memory and for large transfers inside a server. For matrix products and the network, measure.

### Finding the bottleneck

If a program is much slower than the estimate, the limiting component can be identified by changing one factor at a time (see Lecture 1.1 §6). Before that, a comparison with the values of this section can indicate a likely cause. Three cases illustrate this diagnosis.

**The data take another path.** Suppose two GPUs of one server exchange data at 3 GB/s, where about 370 are expected. A factor of a hundred cannot be explained by the usual overhead. On the server above, 3.24 GB/s was the bandwidth of the path through the host [Hugging Face, Smol Training Playbook, We can see 4 such EFA devices per each PCIe switch], which the team had selected deliberately as a baseline. In such a case the program still gives correct results, but slowly.

**The software uses only a part of the bandwidth.** On the same server, the 42 GB/s of a transfer between two servers fell to about 21 when five or more servers took part [Hugging Face, Smol Training Playbook, We can see 4 such EFA devices per each PCIe switch, ‘GPU-to-GPU Internode Communication’]. The cards were not the cause. The communication library had opened one channel to each partner instead of two, and changing one setting restored the bandwidth in this test. The authors warn that the setting may slow an all-to-all [Hugging Face, Smol Training Playbook, We can see 4 such EFA devices per each PCIe switch, ‘GPU-to-GPU Internode Communication’].

**The clock frequency is lower than stated.** The peak of the MI300X assumes 2,100 MHz. In large matrix products with 8 bits it ran at 1,217 MHz [Ambati and Diep 2025, 2.3. Software Efficiency], or 58%. The authors identify the clock frequency and the software as the main reasons for its low share [Ambati and Diep 2025, 2.3. Software Efficiency]. Chips of other vendors reduce their clock frequency too, as the A100 in the background section did.

> **Calculation.** Clock frequency of the MI300X in 8 bits: 1,217 ÷ 2,100 = 58%

**To remember.** Compare the measured rate with the slowest link of the actual path, with the part of it that the software uses, and with the clock frequency under load.

## 7. Design for a given machine

**In short.** Work that requires frequent communication belongs on the fastest links. DeepSeek-V3 was trained on GPUs with reduced bandwidth inside the server, so its developers avoided tensor parallelism, and they limited each token to experts on four servers. To choose between two machines, determine first whether the model fits, then which component limits the work, and then what has to cross the network. The ratio of the limiting rates gives a first estimate of how much more the better machine may cost.

This section treats two decisions. The first is how to partition the work and design a model for a given machine, and the second which machine to choose for given work.

### Placement of work on fast and slow links

Lecture 1.1 §4 calculates the communication volume of each way of partitioning a model, and concludes that methods that communicate in every layer belong on the fastest links. The machine then determines how many parts such a method can use. The authors of Megatron-LM recommend tensor parallelism over at most the GPUs of one server, and pipeline parallelism across servers beyond that [Narayanan et al. 2021, 3.2. Tensor and Pipeline Model Parallelism]. The first, tensor parallelism, splits each layer, and the second, pipeline parallelism, places different layers on different servers.

On an H100 server this allows eight parts, and in a rack of 72 GPUs many more. Communication that overlaps with computation is an exception. A slow link then costs no time, provided that the transfer completes first. Lecture 4.5 §3 places a complete configuration on the links of a cluster.

**To remember.** A layer can be split over as many chips as the fast domain contains. Beyond it, restrict communication to what is infrequent or can overlap with computation.

### An example: DeepSeek-V3 on H800 GPUs

DeepSeek trained its model V3 on 2,048 H800 GPUs [DeepSeek-AI et al. 2024b, Section 3.1 Compute Clusters]. In 16 bits the H800 has the arithmetic rate of an H100, but the bandwidth of its links inside the server was reduced from 900 to 400 GB/s [Zhao et al. 2025a, 4.1. Current Hardware Architecture], to comply with regulations. These are the sums of both directions. In one direction it is 200 GB/s instead of 450. The network cards retained their full bandwidth of 50 GB/s, so the ratio between inside and outside was 4 instead of 9.

**Reduced bandwidth inside the server.** DeepSeek avoided tensor parallelism in training, because of the limited bandwidth [Zhao et al. 2025a, 4.2. Hardware-Aware Parallelism]. The time that this saved can be estimated. At the stated rates of the links, the communication would have added about half to the computation time, and on an H100 server about a fifth. At the 160 GB/s that DeepSeek reached, it would have added about 60%.

> **Calculation.** Communication compared with computation: 9 × 7,168 ÷ (7 × 2) = 4,608 operations for each byte sent; 4,608 ÷ 432 TFLOP/s = 10.7 picoseconds of computation; H800 at 160 GB/s: 6.25 ÷ 10.7 = 59%, at 200 GB/s: 47%; H100 at 370 GB/s: 2.7 ÷ 10.7 = 25%, at 450 GB/s: 21%; One sequence: 4,096 × 7,168 × 2 bytes = 59 MB, and at 150 GB/s: 6.7 ÷ 10.7 = 63%; With 385 TFLOP/s: 12.0 picoseconds, and at 200 and 450 GB/s 42% and 19%

**Lower bandwidth outside the server.** The model is a mixture of experts, as in Lecture 1.1 §4. Most of its layers contain 256 small networks, the experts, and each token is routed to eight of them. In the setup that the authors describe, the experts are distributed over eight servers [Zhao et al. 2025a, 4.3. Model Co-Design: Node-Limited Routing], so a token could require experts on all eight. DeepSeek modified the routing to prevent this: each token is sent to experts on at most four servers [DeepSeek-AI et al. 2024b, Section 3.2 Training Framework, ‘3.2.2 Efficient Implementation of Cross-Node All-to-All…]. If several of its experts are on the same server, the token crosses the network once and is then forwarded over the fast links [Zhao et al. 2025a, 4.3. Model Co-Design: Node-Limited Routing].

The first decision can be reversed on the next machine. The limit of four servers, by contrast, is part of the trained model, which gives up some freedom in the choice of experts to reduce traffic.

If the experts are distributed over several servers, the network can also limit the generation speed in inference, because every new token has to be sent to its experts in one layer after another. Lecture 7.3 §5 calculates this limit.

**To remember.** Reduced bandwidth inside the server led to training without tensor parallelism, and the lower bandwidth of the network led to a limit of four servers for each token.

Tensor parallelism on the H800 and the H100

Tensor parallelism would have added communication time, which can be estimated. Consider a standard layer of width $h$, split over $t$ GPUs, and $b$ sequences of $s$ tokens.

*Computation.* Such a layer has about $12h^{2}$ weights, $4h^{2}$ in attention and $8h^{2}$ in the two matrices after it. Training requires 6 operations for each weight and token (see Lecture 1.1 §1), which is $72\,bsh^{2}$ for the layer and $72\,bsh^{2}/t$ for each GPU.

*Communication.* The layer requires four all-reduces in a training step, each of $bsh$ numbers. In a ring, every GPU sends each buffer $2(t-1)/t$ times (see Lecture 1.1 §4). Together this is $8bsh(t-1)/t$ numbers [Narayanan et al. 2021, 3.2. Tensor and Pipeline Model Parallelism], each with $e$ bytes.

The ratio of the two is

$$
\frac{9h}{(t-1)\,e}
$$

operations for each byte sent. For DeepSeek’s width of 7,168, eight GPUs, and 16 bits, this is 4,608.

In its training, each H800 sustained 432 TFLOP/s [Zhao et al. 2025a, Table 4]. At this rate, 4,608 operations take 10.7 picoseconds (millionths of a microsecond). Sending one byte takes 6.25 picoseconds at the 160 GB/s that DeepSeek reached inside the server, or 59% of that time. At the 370 GB/s measured on an H100 server it takes 2.7, or 25%. With the stated rates of 200 and 450 GB/s the shares are 47% and 21%. The 432 TFLOP/s also count attention to later tokens, which does not contribute to the result. Without it the paper gives 385 [Zhao et al. 2025a, Table 4], and all shares fall by about a tenth, to 42% and 19% at the stated rates.

The calculation is ours. It assumes a standard layer without experts, the same delivered rate for both GPUs, large buffers, and no overlap of computation and communication. DeepSeek does not state the buffer size for which its 160 GB/s hold. A buffer with one sequence of 4,096 tokens has only 59 MB. With the 150 GB/s measured for this size on an H100 server (§6), the share there is 63%. The paper itself gives only the limited bandwidth as its reason.

**To remember.** At the stated rates, the communication adds about half of the computation time on an H800, and about a fifth on an H100. With smaller buffers both shares are higher.

### Choosing a machine for a task

This example compares two generations of Google’s TPU, which one document describes in the same way, but the method applies to any two chips. What the move of a program to another chip requires is the subject of Lecture 1.6.

**The task.** The running example, with 140 GB of weights, is to generate text for a few users at a time. Which chip is preferable to rent, and how much more may the newer one cost?

|                                | TPU v5p | TPU7x | Ratio |
|:-------------------------------|--------:|------:|------:|
| Main memory, GB                |     102 |   206 |   2.0 |
| Bandwidth, TB/s                |    2.77 |  7.38 |   2.7 |
| Arithmetic in 16 bits, TFLOP/s |     459 | 2,307 |   5.0 |

1.  **Does the model fit?** It requires two of the older chips, or one of the newer.
2.  **Which component limits the work?** With few users the work is memory-bound (§1). Two older chips read the 140 GB together in 25 ms and generate at most 40 tokens per second for each user. One newer chip needs 19 ms and generates at most 53.
3.  **What has to cross a link?** The two older chips have to communicate in every layer, which reduces their speed below this limit. The newer chip needs no communication.
4.  **How much may the newer chip cost?** If a higher speed justifies a higher price, the bandwidth is decisive, and that of the newer chip is 2.7 times as large. Up to about 2.7 times the price of one older chip, it generates more tokens for the money. The communication between the older chips raises this limit. If the speed of two older chips is sufficient, the limit is 2, because two of them do the work. For training with large matrix products the arithmetic rate is decisive, and the limit is about 5.0 times. [Calculation: Two chips for one task: Weights: 140 ÷ 102 = 1.4, so 2 TPU v5p; Two TPU v5p: 140 GB ÷ (2 × 2,765 GB/s) = 25 ms, or 39.5 tokens per second; One TPU7x: 140 GB ÷ 7,380 GB/s = 19 ms, or 52.7; Bandwidth: 7,380 ÷ 2,765 = 2.7, arithmetic: 2,307 ÷ 459 = 5.0, memory: 206 ÷ 102 = 2.0; Three TPU v5p: 140 GB ÷ (3 × 2,765 GB/s) = 16.9 ms; Left for the communication: 19.0 − 16.9 = 2.1 ms, ÷ (2 × 80 layers) = 13 µs]

At three times the price, the newer chip would be preferable for training. For a few users the answer is open. Three older chips cost as much as one newer chip and read the weights in 16.9 ms, 2.1 ms faster. In this time they would have to complete two exchanges in each of the 80 layers, with 13 microseconds for each. Only a measurement can decide this.

These results are estimates from data sheets. Before a decision, run the real program on both machines, because it may reach a different share of the peak on each (§6). None of our sources describes how a team compared machines in this way.

**To remember.** Check first whether the model fits, then which component limits the work, then what has to cross a link. The ratio of the limiting rates is a first estimate for the ratio of prices worth paying. Measure before deciding.

## 8. Summary

**In short.** Work is memory-bound unless each byte is used many times, and the required number of uses differs between chips. The paths to other chips have a lower bandwidth than the main memory. Real programs reach only part of the stated rates.

- **The chip.** Matrix units perform nearly all the arithmetic. A memory hierarchy supplies them, in which the memories closer to the units are faster and smaller. Large matrix products are compute-bound, whereas generating text for a few users is memory-bound.
- **Number formats.** Fewer bits reduce memory and transfer time. The gain in arithmetic rate depends on the chip.
- **Comparing chips.** Compare dense rates in the same format, and note their date. The balance point identifies what limits a chip, not how fast it is. It has to be looked up for each chip.
- **Links.** The fast domain ends at the server, the rack, or the grid. Beyond it, each GPU of the systems compared has 4 to 18 times less bandwidth.
- **Topology.** Through a switch all partners are equivalent. In a grid, communication between neighbours is faster than between distant chips.
- **Measurement.** Assume about 80% of the stated rate for the main memory and for large transfers inside a server. Matrix products and the network range from less than half to more than 90%, so measure them.
- **Design.** Keep the most frequent communication on the fastest links. When choosing a machine, compare the rate that limits the work.

Five values are worth memorising, as orders of magnitude for a server with H100 GPUs. Other machines require their own.

| Quantity                                      |                                                Value |
|:----------------------------------------------|-----------------------------------------------------:|
| Bandwidth of the main memory                  |                                               3 TB/s |
| Balance point in 16 bits                      |                              300 operations per byte |
| Between two GPUs of a server, large transfers |                              370 GB/s, of 450 stated |
| Through the network, for each GPU             |                                40 GB/s, of 50 stated |
| Latency between GPUs of two servers           | about 50 microseconds, measured on servers at Amazon |

## 9. Open questions

- **How fast are the newest chips in practice?** For the MI455X, Trainium3, and the Maia 200, the sources used here contain only the vendors’ own figures. For Rubin and the TPU7x there are first results from MLPerf [MLPerf Training v6.1: Bigger Clusters, Broader Hardware, Who submitted, and why], a common benchmark in which the vendors measure their own systems under the same rules. They give the time for a whole job. Meta and NVIDIA have measured a layer with experts on Rubin, in kernels that combine the matrix products with the exchange between GPUs [Meta and NVIDIA Accelerate a Muse Spark Open Pretraining Wor, TorchTitan and PyTorch]. A GPU reached 2,370 TFLOP/s in 16 bits [Meta and NVIDIA Accelerate a Muse Spark Open Pretraining Wor, Training Benchmark (64 GPUs on NVL72)], 59% of the stated peak, and 3,736 in 8 bits [Meta and NVIDIA Accelerate a Muse Spark Open Pretraining Wor, Training Benchmark (64 GPUs on NVL72)], only 21% of it. [Calculation: Rubin in the measurement: 2,370 ÷ 4,000 = 59%; 3,736 ÷ 17,500 = 21%] They describe these results as early.
- **Can one model suit several machines?** DeepSeek’s limit of four servers was designed for one cluster. No source read here measures how much performance such a model loses on a larger domain or on a grid.
- **How large should the fast domain be?** A larger one accelerates communication but lets one fault interrupt more chips (§5). The comparisons we found are simulations.
- **Which other limits belong on a data sheet?** The throughput of exponentials or the bandwidth of the cache can limit a program, but vendors do not always publish them.

## 10. Check yourself

**Explain**

1.  Why does the balance point of a chip not determine how fast it is? Give an example with two chips.
2.  Three transfers run at the same time between different pairs of chips. Why can they slow each other down in a grid, but not through a switch?

**Estimate**

3.  A chip has a peak of 1,800 TFLOP/s in 16 bits, and its main memory a bandwidth of 6 TB/s. What is its balance point? What share of its peak can it reach when it generates text for 60 users at once, if only the weights are counted?
4.  A model has 40 billion weights in 8 bits. How long does it take to transfer it to an H100 from another GPU of the server, and from another server? Give a lower bound and an expected value.

**Diagnose**

5.  A program with large matrix products reaches 55% of the stated peak. The memory bandwidth is not the limit. What do you check first?
6.  In a job on six servers, transfers between two of them run at 21 GB/s, although each GPU has 50 GB/s of network bandwidth. With three servers in the job the rate was twice as high. What is a likely cause?

**Decide**

7.  An H100 has 80 GB, 3.35 TB/s, and 989 TFLOP/s in 16 bits. An MI355X has 288 GB, 8 TB/s, and 2,500 TFLOP/s. The running example is to generate text for a few users at a time. How many chips of each kind are required for the weights, how many tokens per second can a user receive at most, and up to which ratio of prices is the MI355X the better choice?
8.  You have servers with four GPUs each, fast links inside, and a slow network between them. A model has to be partitioned over 16 GPUs. Which arrangement do you choose?

Answers

1.  It is the ratio of two rates, arithmetic and bandwidth, and identifies which of them limits the work. With 200 operations per byte, Trainium3 is fully utilised at 632 TFLOP/s, whereas a GPU of the GB200 is memory-bound at 1,600 (§3).
2.  In a grid the data pass through other chips, and transfers whose routes overlap share the links between them. Through a switch, each transfer uses only the link of its sender and that of its receiver (§5).
3.  1,800 ÷ 6 = 300 operations per byte. With 60 users there are 60 operations per byte, so the chip reaches at most 20% of its peak, or 360 TFLOP/s (§1).
4.  The model has 40 GB. The lower bounds are 40 ÷ 450 = 0.09 seconds and 40 ÷ 50 = 0.8 seconds. With the measured 370 and 42 GB/s, expect about 0.11 and 0.95 seconds (§4, §6).
5.  The clock frequency that the chip sustains under this load, compared with the one assumed for the peak, and the maturity of the software for this kind of product. Check also that the peak is the dense one for the right number format. A sparse peak would be twice as high (background, §6).
6.  Half of the bandwidth indicates the software and not the cards. The communication library may use fewer channels when more servers take part. Examine this setting (§6).
7.  Two H100, or one MI355X. Two H100 read the weights in 20.9 ms, which gives at most 48 tokens per second. One MI355X needs 17.5 ms, which gives 57. The bandwidth of one MI355X is 2.4 times that of one H100, so up to about 2.4 times the price it generates more tokens for the money. The H100s also have to communicate in every layer, which raises this limit. If the speed of two H100 is sufficient, the limit is 2 (§7).
8.  Use tensor parallelism over the four GPUs of one server at most, and pipeline parallelism between servers, so that only the results between two groups of layers cross the network (§7). If the model fits on one server and the 16 GPUs serve only the speed, data parallelism is another possibility: every server then holds the whole model and processes different data (see Lecture 1.1 §4).

## 11. Limits of the evidence

**In short.** Peak rates are stated by the vendors, and some of them in documents that are marked as preliminary. Independent measurements exist mainly for chips of NVIDIA, and a few for one of AMD. Conclusions about the other chips are based on data sheets.

Three limitations matter most for the conclusions.

- **Data sheets are not measurements.** The comparison in §3 uses the vendors’ own peaks. Where a vendor contradicts itself, as with Rubin, we cannot determine which value is right.
- **Few chips have been measured.** The ranges in §6 are taken from three studies. They cover the H100, several Blackwell chips, and the MI300X. In none of them were the links, the memory, or the arithmetic of a TPU, a Trainium, or a Maia measured. The low values may change with newer software.
- **Some calculations are ours.** They are marked with the sign that opens them. The largest are the time that tensor parallelism would have cost DeepSeek and the choice between two machines. They have not been verified on a machine.

Power, cooling, and prices are not covered in this lecture, although they often determine which machine is purchased and how many fit into a building. General descriptions without a coloured underline are common knowledge in the field.

**To remember.** Treat a stated rate as an upper limit, and measure on the machine you plan to use.

## Further reading

- *How to Think About GPUs* (2025), a chapter of *How to Scale Your Model*: the components of a GPU and its networks compared with a TPU, with exercises (How to Scale Your Model, Ch. 12).
- Zhao et al., *Insights into DeepSeek-V3* (2025): how one team designed a model for its machine, and which improvements it recommends for future hardware (Zhao et al. 2025a).
- Hugging Face, *The Smol Training Playbook* (2025), the chapter on infrastructure: how to measure the bandwidth of every path of a server (Hugging Face, Smol Training Playbook).
- Gholami et al., *AI and Memory Wall* (2024): why arithmetic has grown faster than memory bandwidth over twenty years (Gholami et al. 2024).

## References

- Ambati and Diep 2025. AMD MI300X GPU Performance Analysis. https://arxiv.org/abs/2510.27583
- AMD 2025, CDNA 4 whitepaper. AMD CDNA™ 4 ARCHITECTURE. https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf
- AMD 2025, MI355X product page. AMD Instinct™ MI355X GPUs. https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html
- AMD 2026, MI400 series page. AMD Instinct™ MI400 Series GPUs. https://www.amd.com/en/products/accelerators/instinct/mi400.html
- AWS 2025, Trn3 announcement. Announcing Amazon EC2 Trn3 UltraServers for faster, lower-cost generative AI training. https://aws.amazon.com/about-aws/whats-new/2025/12/amazon-ec2-trn3-ultraservers/
- AWS, Trn3 UltraServers page. Amazon EC2 Trn3 UltraServers. https://aws.amazon.com/ec2/instance-types/trn3/
- Deep dive into the Maia 200 architecture. Deep dive into the Maia 200 architecture. https://techcommunity.microsoft.com/blog/azureinfrastructureblog/deep-dive-into-the-maia-200-architecture/4489312
- DeepSeek-AI et al. 2024b. DeepSeek-V3 Technical Report. https://arxiv.org/abs/2412.19437
- Gangidi et al. 2024. RDMA over Ethernet for Distributed AI Training at Meta Scale. https://cs.stanford.edu/~keithw/sigcomm2024/sigcomm24-final246-acmpaginated.pdf
- Gholami et al. 2024. AI and Memory Wall. https://arxiv.org/abs/2403.14123
- Google Cloud, TPU7x documentation. TPU7x (Ironwood). https://docs.cloud.google.com/tpu/docs/tpu7x
- Grattafiori et al. 2024. The Llama 3 Herd of Models. https://arxiv.org/abs/2407.21783
- How to Scale Your Model, Ch. 12. How to Scale Your Model: How to Think About GPUs. https://jax-ml.github.io/scaling-book/gpus
- Hugging Face, Smol Training Playbook. The Smol Training Playbook: The Secrets to Building World-Class LLMs. https://huggingfacetb-smol-training-playbook.hf.space/
- Inside NVIDIA Groq 3 LPX: The Low-Latency Inference Accelera. Inside NVIDIA Groq 3 LPX: The Low-Latency Inference Accelerator for the NVIDIA Vera Rubin Platform. https://developer.nvidia.com/blog/inside-nvidia-groq-3-lpx-the-low-latency-inference-accelerator-for-the-nvidia-vera-rubin-platform/
- Inside NVIDIA Rubin GPU Architecture: Powering the Era of Ag. Inside NVIDIA Rubin GPU Architecture: Powering the Era of Agentic AI. https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/
- Jouppi et al. 2017. In-Datacenter Performance Analysis of a Tensor Processing Unit. https://arxiv.org/abs/1704.04760
- Jouppi et al. 2023. TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning with Hardware Support for Embeddings. https://arxiv.org/abs/2304.01433
- Jouppi et al. 2026. Google's Training Supercomputers from TPU v2 to Ironwood: Architectural Stability, Scale, Resilience, Power Efficiency, and Sustainability Across Five Generations. https://arxiv.org/abs/2606.15870
- Li et al. 2026n. Dissecting NVIDIA Blackwell: Tensor Memory And The Limits Of Isolated Kernel Benchmarks. https://arxiv.org/abs/2612.19167
- Meta and NVIDIA Accelerate a Muse Spark Open Pretraining Wor. Meta and NVIDIA Accelerate a Muse Spark Open Pretraining Workload 4× on Vera Rubin NVL72 with TorchTitan. https://pytorch.org/blog/meta-and-nvidia-accelerate-a-muse-spark-open-pretraining-workload-4x-on-vera-rubin-nvl72-with-torchtitan/
- Micikevicius et al. 2022. FP8 Formats for Deep Learning. https://arxiv.org/abs/2209.05433
- MLPerf Training v6.1: Bigger Clusters, Broader Hardware. MLPerf Training v6.1: Bigger Clusters, Broader Hardware. https://mlcommons.org/2026/11/mlperf-training-v6-1-insights/
- Narayanan et al. 2021. Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM. https://arxiv.org/abs/2104.04473
- NVIDIA 2022, Hopper architecture post. NVIDIA Hopper Architecture In-Depth. https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/
- NVIDIA 2024, Blackwell technical brief. NVIDIA Blackwell Architecture Technical Brief. https://catalogone.com/wp-content/uploads/2024/06/NVIDIA-Blackwell-Technical-Brief.pdf
- NVIDIA 2026, Vera Rubin platform post. Inside the NVIDIA Vera Rubin Platform: Six New Chips, One AI Supercomputer. https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/
- NVIDIA et al. 2025b. Pretraining Large Language Models with NVFP4. https://arxiv.org/abs/2509.25149
- NVIDIA Vera Rubin NVL72. NVIDIA Vera Rubin NVL72. https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/
- Rouhani et al. 2023. Microscaling Data Formats for Deep Learning. https://arxiv.org/abs/2310.10537
- Shah et al. 2024. FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision. https://arxiv.org/abs/2407.08608
- Shou et al. 2025. InfiniteHBD: Building Datacenter-Scale High-Bandwidth Domain for LLM with Optical Circuit Switching Transceivers. https://arxiv.org/abs/2502.03885
- TechPowerUp 2025, UEC 1.0 release. Ultra Ethernet Consortium Announces the Release of UEC Specification 1.0. https://www.techpowerup.com/337944/ultra-ethernet-consortium-announces-the-release-of-uec-specification-1-0
- Trainium3 Architecture Guide for NKI. Trainium3 Architecture Guide for NKI. https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium3_arch.html
- Wang et al. 2023a. Rail-only: A Low-Cost High-Performance Network for Training LLMs with Trillion Parameters. https://arxiv.org/abs/2307.12169
- Wikipedia, UALink. UALink. https://en.wikipedia.org/wiki/UALink
- Zadouri et al. 2026. FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling. https://arxiv.org/abs/2603.05451
- Zhao et al. 2025a. Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures. https://arxiv.org/abs/2505.09343
- Zuo et al. 2025. Serving Large Language Models on Huawei CloudMatrix384. https://arxiv.org/abs/2506.12708
