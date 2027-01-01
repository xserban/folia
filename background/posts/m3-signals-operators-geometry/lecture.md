# Signals, operators, symmetry, and imaging

Source: https://xserban.github.io/folia/background/posts/m3-signals-operators-geometry/ · Version 0.11 (2027-01-01) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Trefethen, FD and spectral methods ch. 2, PROPERTIES OF THE DISCRETE FOURIER TRANSFORM], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture explains how one signal can be described by its values or by its waves, and what is lost when either description is known only in part. It follows eight temperatures on a steel ring, constructed for this purpose, through filters, networks of points, learned operators, turns, and the recording of an image. No other lecture is needed beforehand.*

## Introduction

A network that predicts blood flow contains a Fourier layer. A second network exchanges values between the points of a mesh, and a third one learns from images of a scanner. Such parts can be used without asking what they do with a signal. In the same way, many engineers have seen a spectrum on the screen of a measuring device without asking what was lost on the way to it. Both questions have the same answer, and it is the subject of this lecture.

A signal, a field, or an image can be described in more than one way. The usual description gives a value at each place or time. Another one gives the size and the delay of the waves of which the signal consists. Nothing changes in the signal, but some questions that are hard in one description are easy in the other. An average over neighbours, for instance, takes many multiplications and additions per point, and for a wave it is one multiplication.

In practice, each description is known only from a limited record: some samples, a grid, some lines of a scan. The limits of the two descriptions mirror each other, and the whole lecture uses one rule: *a coarse spacing folds, and a short range blurs*. Folding means that two different things can no longer be told apart. Blurring means that one thing is spread over its neighbourhood.

**Running example.** A thin steel ring with a radius of 5 cm carries eight thermometers at equal distances. The ring is warmer than the room, and the thermometers show by how much: 15, 14.95, 12, 10.71, 9, 5.05, 4, and 9.29 °C. We constructed this ring. Its eight values return in most sections. They are split into waves, averaged, calculated forward in time, turned, and at last read as one line of an image in a scanner.

**Outline.** The background introduces the ring. Section 1 explains why one complex number can hold the size and the delay of a wave, and Section 2 finds the waves in a list of samples. Section 3 asks what too few samples do. Section 4 shows that averaging neighbours and multiplying waves are the same operation. Section 5 treats signals that need many waves: products, kinks, and edges. Section 6 connects waves in time, such as the heartbeat, with waves in space. Section 7 replaces the ring by a network of points without any order. Sections 8 and 9 describe operators, which turn whole functions into functions, and ask when a learned operator is independent of the grid. Section 10 treats symmetry. Sections 11 and 12 apply everything to magnetic resonance images and to velocities measured with them.

**To remember.** Two questions lead through this lecture. In which description is the question easy? And what does the limited record of this description lose?

## Background: a ring with eight thermometers

A ring is a good first example, because it has no ends. Whoever goes around it returns to the start, and every signal on it is periodic: it repeats after one turn. The position is an angle $\theta$, from 0° to 360°. The thermometers stand at 0°, 45°, 90°, and so on, and two neighbours are 3.9 cm apart along the ring. The temperature $f(\theta)$ is always counted above the temperature of the room.

We chose the temperature such that it consists of very few waves:

$$
f(\theta) = 10 + 3\cos\theta + 4\sin\theta + 2\cos 2\theta \quad (\text{in °C}).
$$

The first term is the mean. The next two go up and down once per turn, and the last one twice per turn. The number of periods per turn is called the wavenumber and is written $k$. The formula contains only $k = 0$, 1, and 2. Nobody who reads the eight thermometers sees this at once. It is the aim of Section 2 to get from the eight values back to the formula.

**Figure 1.** Eight temperatures and a handful of waves are two descriptions of the same signal. On the left, the ring with its thermometers (the stronger the shade, the warmer). On the right, the temperature along the unrolled ring. *Try:* switch the waves on one after the other, and watch the sum approach the eight readings. *Simplified:* real temperatures contain more waves, and thermometers have errors.

Later sections let the ring cool. By this we mean that its temperatures even out, because heat flows along the steel from warm to cold places. We assume that the ring is insulated against the air, so that no heat is lost and the mean stays the same, and we use the same round values for steel as **M1** and its heated rod. Two other simplifications hold everywhere: the ring is so thin that only the angle matters, and the thermometers are exact unless noise is mentioned.

The ring is special in three ways. It is periodic, its points have equal distances, and its temperature has only a few waves. Each of these properties will be given up at some point, and the text says what then changes.

## 1. Size and delay in one number

**In short.** A wave with a known number of periods has two properties: its size, and the place or time at which its peak comes. Waves that are delayed against each other do not add like ordinary numbers. Written as arrows, they do. A complex number is such an arrow, and multiplying by a complex number changes the size of a wave and delays it. This is why complex numbers appear in Fourier layers, pulsating flow, and scanners. It works as long as waves are added, scaled, and delayed, and needs care as soon as they are squared.

### Adding waves with a delay

The ring contains $3\cos\theta + 4\sin\theta$. The two terms have the same wavenumber, and their sum is again a single wave with one period per turn. Its size is not 7. The sine has its peak at 90°, where the cosine is zero, so the two peaks never coincide. The sum is

$$
3\cos\theta + 4\sin\theta = 5\cos(\theta - 53.1°).
$$

The *size* of the wave, also called its amplitude, is 5 °C, and its peak is delayed to 53.1°. This delay is called the phase. The numbers 3, 4, and 5 are the sides of a right-angled triangle, and this is the key to the general case.

> **Calculation.** The sum of the two waves: Size: √(3² + 4²) = 5 °C; Delay: the angle with the tangent 4 ÷ 3, 53.1°; Check at 0°: 5 × cos 53.1° = 3, and at 90°: 5 × cos 36.9° = 4

Draw each wave as an arrow. The length is the size of the wave, and the direction is the angle of its peak. The cosine of size 3 points to the right, and the sine of size 4, with its peak at 90°, points upwards. Put one arrow at the end of the other. The arrow from the beginning to the end has the length 5 and the direction 53.1°. Waves with the same wavenumber add like arrows.

**Figure 2.** The size of a sum of two waves depends on their delay. On the left, the two waves as arrows, and their sum. On the right, the waves themselves. *Try:* change the delay of the second wave until the sum is as large as possible, and then as small as possible. *Simplified:* both waves have the same number of periods. Waves with different numbers do not form a single wave.

### The arrow as a complex number

A complex number is an arrow in a plane, written with two coordinates: $z = a + \mathrm{i}b$, where $a$ counts to the right and $b$ upwards. What makes it more useful than two separate numbers is its multiplication. If two complex numbers are multiplied, their lengths are multiplied and their angles are added. The number $\mathrm{i}$ has the length 1 and the angle 90°, so a multiplication by $\mathrm{i}$ turns an arrow by a quarter turn. Two quarter turns reverse it, and this is the meaning of $\mathrm{i}^2 = -1$.

The number with the length 1 and the angle $\theta$ is written $e^{\mathrm{i}\theta} = \cos\theta + \mathrm{i}\sin\theta$. When $\theta$ grows, this arrow turns, and its horizontal coordinate is a cosine. Every wave with one period per turn is therefore the horizontal coordinate, the *real part*, of a turning arrow:

$$
5\cos(\theta - 53.1°) = \operatorname{Re}\left(C\,e^{\mathrm{i}\theta}\right), \qquad C = 5\,e^{-\mathrm{i}\,53.1°} = 3 - 4\mathrm{i}.
$$

The number $C$ does not turn. It holds the size and the delay of the wave, and nothing else is needed. The minus sign is a convention: a later peak belongs to an angle that is turned backwards. In general, $a\cos\theta + b\sin\theta$ has $C = a - \mathrm{i}b$.

**To remember.** One complex number holds the size and the delay of a wave: its length is the size, and its angle is the delay, here with a minus sign. Waves of the same wavenumber add like arrows.

### Devices that scale and delay

The gain comes when something acts on the wave. Many things act on a wave only by changing its size and by delaying it. In the lecture on flow in tubes (**cm4**, section 2), the pressure difference along the vessel swings once per heartbeat, and the flow in the carotid artery, the artery of the neck, follows with a delay of 75°, about a fifth of a period. In a beat of 0.83 s, this is about 0.17 s. To describe the action, one complex number is enough, and “act on the wave” means “multiply by this number”.

> **Calculation.** Delay of the flow in time: 75° ÷ 360° = 0.208 of a beat; 0.208 × 0.833 s = 0.17 s (amounts from cm4, section 2)

The same holds for the slope of a wave. The slope of $\cos k\theta$ is $-k\sin k\theta$: it is $k$ times larger, and its peak comes a quarter of a period earlier. In complex numbers, this is a multiplication by $\mathrm{i}k$. Calculus becomes algebra, as long as one wave is considered at a time.

When is it allowed to calculate with a complex temperature, which does not exist? The device has to be *linear*: the answer to a sum is the sum of the answers, and a doubled input gives a doubled output. It also has to turn real signals into real signals. The real part then passes through the calculation undisturbed, and one may take it at the end. The device must furthermore not change during the signal, or else a wave would not remain a wave with the same number of periods.

For products this fails. The square of a cosine is never negative, and the real part of $(e^{\mathrm{i}\theta})^2$ is $\cos 2\theta$, which is. In a nonlinear step one therefore returns to real values, multiplies there, and looks for the waves of the result. Section 5 shows what then happens.

**To remember.** A linear device that treats all places or times alike multiplies each wave by one complex number. Before a product or another nonlinear step, go back to the real values.

### Waves that turn backwards

A real wave can also be written without “the real part of”. Add to the turning arrow its mirror image, which turns the other way. The vertical coordinates cancel, and the horizontal ones add up:

$$
\cos\theta = \tfrac12 e^{\mathrm{i}\theta} + \tfrac12 e^{-\mathrm{i}\theta} .
$$

The ring then has the wavenumbers $-2, -1, 0, 1, 2$. A negative wavenumber is an arrow that turns backwards. In a real signal it contains nothing new: the numbers at $k$ and $-k$ always have the same length and opposite angles. The advantage is that all waves have the same form $e^{\mathrm{i}k\theta}$, and no case needs a separate rule. The size of the wave is split into two halves, so that the ring has the coefficients $c_1 = (3-4\mathrm{i})/2$ and $c_{-1} = (3+4\mathrm{i})/2$, and $c_2 = c_{-2} = 1$.

## 2. From samples to waves

**In short.** To find out how much of a wave is in a signal, multiply the two at each sample and take the mean. The other waves cancel, if the samples are evenly spaced, the record is one full period, and no wave is too fine for the samples. This is the discrete Fourier transform. It turns eight numbers into eight numbers and loses nothing, so that one can go back at any time. The squares of the sizes show how the strength of the signal is shared among the waves. A fast method makes the calculation cheap even for millions of points, if they lie on an even grid.

### Matching with a wave

How does one find the 3 of $3\cos\theta$ in the eight readings? Multiply each reading by the value of $\cos\theta$ at its place, and take the mean of the eight products. Where the signal is high and the cosine is high too, the product is large. Where the signal follows another wave, positive and negative products cancel.

| Place         |  0° |   45° | 90° |  135° | 180° |  225° | 270° |  315° | Mean |
|:--------------|----:|------:|----:|------:|-----:|------:|-----:|------:|-----:|
| Reading, °C   |  15 | 14.95 |  12 | 10.71 |    9 |  5.05 |    4 |  9.29 |   10 |
| times $\cos\theta$ |  15 | 10.57 |   0 | −7.57 |   −9 | −3.57 |    0 |  6.57 |  1.5 |
| times $\sin\theta$ |   0 | 10.57 |  12 |  7.57 |    0 | −3.57 |   −4 | −6.57 |    2 |
| times $\cos 2\theta$ |  15 |     0 | −12 |     0 |    9 |     0 |   −4 |     0 |    1 |

The means are 1.5, 2, and 1, half of the 3, 4, and 2 in the formula. The half appears because the mean of $\cos^2\theta$ over a turn is ½ and not 1. In the complex form, one multiplication does the work of two, and the half needs no special attention:

> **Calculation.** Waves of the eight readings: Means of the products: 1.5, 2, and 1; The mean of cos² over the eight places is ½, so the sizes are twice as large: 3, 4, and 2; The mean of the readings is 10

$$
c_k = \frac1N\sum_{j=0}^{N-1} f_j\,e^{-\mathrm{i}k\theta_j}, \qquad \theta_j = \frac{2\pi j}{N} .
$$

Here $f_j$ is the reading at the place $j$, and $N = 8$ is the number of places. The minus sign turns the wave back, so that the part of the signal that turns with $e^{\mathrm{i}k\theta}$ stands still and survives the mean. This formula is the discrete Fourier transform. For $k = 1$ it gives $1.5 - 2\mathrm{i}$, as it should.

### Eight numbers in, eight numbers out

The eight readings give eight coefficients, for $k = -3$ to $4$. To return, add the waves:

$$
f_j = \sum_{k} c_k\,e^{\mathrm{i}k\theta_j} .
$$

The result is not an approximation. At the eight places it agrees exactly with the readings, whatever they are, because eight waves are as many as eight numbers need. The transform is a change of description, and no information is gained or lost.

The transform also keeps the account of the total strength. The mean of the squared readings is 114.5. The sum of the squared lengths of the coefficients is $10^2 + 2 \times 2.5^2 + 2 \times 1^2$, which is the same number. This equality is called Parseval’s identity. It allows one to say which share of a signal belongs to which waves. Of the deviation from the mean, whose mean square is 14.5, the wave with one period carries 86%. A list of these shares is the *spectrum* on the screen of a measuring device. Such a screen usually shows only the sizes. Without the delays one cannot go back: many different signals have the same sizes.

> **Calculation.** Strength of the signal, counted twice: Mean of the squared readings: 114.5; Waves: 100 + 2 × 2.5² + 2 × 1² = 114.5; Without the mean: 12.5 + 2 = 14.5; Share of the wave k = 1: 12.5 ÷ 14.5 = 86%

**To remember.** The discrete Fourier transform writes $N$ evenly spaced samples of one period as $N$ waves, and it loses nothing. Sizes alone, as on most screens, are not enough to go back.

### What happens between the samples

The sum of waves can also be evaluated between the thermometers. For the ring, this gives the true temperature, because it contains only the wavenumbers up to 2. Without such knowledge the samples cannot tell, as Section 3 shows.

For a function that is known everywhere, the mean over the samples becomes an integral over the period, and the number of waves has no limit. The sum of waves is then the Fourier series of the function. For a signal that is not periodic at all, such as a single pulse, the wavenumbers lie arbitrarily close together, and the sum becomes an integral as well. All three forms do the same thing. Data in a computer are always samples of a finite stretch, so that the first form is the one that is calculated.

### The fast transform

Taken literally, the formula needs $N$ products for each of $N$ waves. For 65,536 samples these are 4.3 billion. The products contain many repetitions, and the fast Fourier transform uses them: it splits the samples into those with even and odd numbers, transforms each half, and combines the results. This recursion is fast [Trefethen, FD and spectral methods ch. 2, PROPERTIES OF THE DISCRETE FOURIER TRANSFORM]: the number of steps grows like $N\log N$ instead of $N^2$. For 65,536 samples this is a factor of about 4,000.

> **Calculation.** Cost of the fast transform: Directly: 65,536² = 4.3 billion products; Fast: about 65,536 × log₂ 65,536 = 65,536 × 16 = 1.05 million; Ratio: 4,096

Fourier layers and scanners depend on this speed. The method has a price that is easily forgotten: the samples have to be evenly spaced. On the irregular points of a mesh in an artery, the repetitions are missing, and the calculation costs the square of the number of points again [Azizzadenesheli et al. 2023, Section 2.2 Formulation].

**To remember.** The fast Fourier transform makes waves cheap, and it needs an even grid. On irregular points, a method based on it has to interpolate first or to pay more.

Counting waves in different lectures

Wavenumbers are counted in four ways in this field, and confusing them is a common source of errors.

| Count                                                                             | Wave                                        | Where                                                                          |
|:----------------------------------------------------------------------------------|:--------------------------------------------|:-------------------------------------------------------------------------------|
| Periods per turn, or per record: $k$, a whole number                          | $e^{\mathrm{i}k\theta}$, or $e^{2\pi\mathrm{i}kx}$ on a record of length 1 | Sections 1 to 10, **pn2**, **t2**                                              |
| Periods (cycles) per metre, or per second: $k_x = k/L$ for a record of length $L$ | $e^{2\pi\mathrm{i}k_xx}$                                     | Sections 6, 11, and 12, scanners                                               |
| Radians per metre, or per second: $2\pi k_x$                                         | $e^{\mathrm{i}\kappa x}$ with $\kappa = 2\pi k_x$                        | textbooks on physics, and the angular frequency $\omega$ in **cm1** and **cm4** |
| Half-waves on a rod                                                               | $\sin(k\pi x)$                                     | **M1**, **M2**, **M9**                                                         |

A half-wave on a rod is half a period. A wave that is called $k = 10$ in M1 has five periods on the rod.

The factor $1/N$ also has no fixed place. Here it stands in the way to the waves. Most programs put it into the way back, and some share it. Before coefficients of two programs are compared, test both with a signal that is 1 everywhere. The coefficient for $k = 0$ is 1 in our convention, and $N$ in the most common one.

Why all other waves cancel

Two different waves that both fit a whole number of times into the record have the mean product zero on evenly spaced samples, and this is the reason why the matching works.

Multiply the wave $e^{\mathrm{i}m\theta_j}$ by the backward wave $e^{-\mathrm{i}k\theta_j}$. The product is $e^{\mathrm{i}(m-k)\theta_j}$. For $m = k$ it is 1 at every place, and its mean is 1. For $m \neq k$ it is an arrow that turns by the same angle from one place to the next, and that has come back to its start after all $N$ places. Its positions form a regular star, or go around such a star several times, and the arrows of a regular star add up to zero.

There is one exception. If $m - k$ is a multiple of $N$, the arrow makes full turns from one place to the next. It then always points to the right, and the mean is 1 although the two waves differ. This exception is the subject of the next section.

#### Research: in which sense a Fourier series returns the function (research level)

For samples, the way back is exact. For functions, “the series converges” has several meanings. Take a function with finite energy on one period and the sum of its waves up to $K$. The mean square of the difference tends to zero as $K$ grows. This always holds and is the cleanest statement [Osgood, EE 261 notes, Section 1.14 Notes on Convergence of Fourier Series]. It says nothing about single points.

If the function is continuous and the sizes $|c_k|$ have a finite sum, the largest difference tends to zero as well, since it is at most the sum of the sizes that were left out. The sum is finite, for instance, if the slope of the continuous function has finite energy. At a jump it fails: the largest difference never becomes small, as Section 5 shows. For functions that are merely continuous, there are examples whose series does not converge at some points.

The energy identity for functions reads $\frac{1}{2\pi}\int|f|^2 = \sum_k|c_k|^2$, with all whole numbers $k$. It links the smoothness of a function with its coefficients. The slope has the coefficients $\mathrm{i}kc_k$, so the mean square of the slope is $\sum k^2|c_k|^2$, and each further derivative adds another factor $k^2$. The measures of size in **M1** weight the waves in this way.

## 3. Too few samples

**In short.** On eight evenly spaced points, a wave with seven periods gives the same readings as a wave with one period. Whatever is too fine for the samples is not missing in the result. It appears as a coarser wave that looks real. To avoid this, take more than two samples per period of the finest wave, or remove the fine waves before sampling. A record that is too short has another effect: each wave is smeared over its neighbours. The same pair of effects appears when the roles of places and waves are exchanged.

### A wave in the disguise of another

Suppose that the temperature of the ring has a fine ripple, $\cos 7\theta$, with a size of 1 °C and seven periods per turn. What do the eight thermometers see? At 0° the ripple is 1. At 45° it is $\cos 315°$, and this is the same as $\cos 45°$. At 90° it is $\cos 630° = \cos 270°$, the same as $\cos 90°$. At each thermometer, the ripple has the value of a wave with one period.

The eight readings then contain $4\cos\theta$ instead of $3\cos\theta$. The transform reports, correctly for these readings, a wave of 5.7 °C at 45° instead of 5 °C at 53°. Nothing in the eight numbers gives a hint that this is wrong.

> **Calculation.** The ring with a ripple, read at eight points: The ripple cos 7θ has the values of cos θ, so 3 becomes 4; Size: √(4² + 4²) = 5.66 °C instead of 5 °C; Delay: 45° instead of 53°

**Figure 3.** On eight points, a wave with seven periods looks exactly like a wave with one period. Above, the true wave, its samples, and the coarsest wave through them. Below, the wavenumber that is read against the true wavenumber. *Try:* raise the true wavenumber slowly from 1 to 9, and then change the number of points. *Simplified:* a single cosine without noise.

The reason is simple. From one thermometer to the next, the ripple advances by $7 \times 45° = 315°$. An arrow that turned forward by 315° cannot be told from one that turned back by 45°. In general, the wavenumbers $k$ and $k + N$ agree at all $N$ points, as do $k + 2N$, $k - N$, and so on. The transform reports the one that is closest to zero:

$$
k_\text{read} = k - N\cdot\operatorname{round}\!\left(\frac{k}{N}\right) .
$$

For $k = 7$ and $N = 8$ this is $-1$, which for a cosine is the same as 1. This effect is called aliasing, because a wave appears under another name. We also say *folding*: the axis of the wavenumbers is folded at $N/2$, and waves that lie on top of each other are added.

### How many points are enough

The largest wavenumber that is still read as itself is just below $N/2$. This limit is the Nyquist wavenumber. It corresponds to two points per period [Trefethen, FD and spectral methods ch. 2, EFFECT OF DISCRETIZATION ON THE FOURIER TRANSFORM]. A signal that contains no wavenumber above $K$ is called band-limited. For such a periodic signal, $N \ge 2K + 1$ evenly spaced samples determine everything, also between the points. This statement is the sampling theorem.

For the ring, $K = 2$, and five thermometers would do. With four, the wave $2\cos 2\theta$ sits exactly on the limit. At 0°, 90°, 180°, and 270°, it is 2, −2, 2, −2, and is still seen. But a wave $\sin 2\theta$ would be zero at all four places. On the limit itself, one half of the information is lost, and for this reason the rule says *more* than two points per period.

The rule gives the minimum for even samples, exact readings, and a sharp limit of the band. With noise and a signal whose fine waves fade slowly, one takes more.

**To remember.** On $N$ evenly spaced points per period, the wavenumbers $k$ and $k \pm N$ cannot be told apart. Waves up to $K$ are read correctly if the signal contains nothing finer and $N > 2K$.

### Before the samples are taken

After sampling, no calculation can separate the ripple from the true wave, because the two give the same numbers. The remedy has to come before. Suppose that each thermometer does not touch the ring at a point but averages the temperature over the 45° around it. The ripple then goes up and down almost once under each thermometer, and its size falls to 14%. The wave with one period keeps 97%. A measuring device that averages over the distance of its samples is therefore partly protected.

> **Calculation.** A thermometer that averages over 45°: The mean of a wave over a width of one eighth of a turn is sin(πk/8) ÷ (πk/8) of its size; k = 1: 0.974; k = 7: 0.139

Data of a simulation need the same care. Keeping every tenth point of a fine solution, in order to train a network on a coarse grid, folds its fine waves into the coarse ones. Removing the fine waves first avoids this. A plain average over each ten points only reduces it: a wave just beyond the limit keeps almost half of its size and is folded. In both cases, the network learns a filtered field, and a report should say so.

> **Calculation.** Average over ten points, then every tenth of 80 points: Share that is left of the wave k: sin(πk/8) ÷ (10 sin(πk/80)); k = 5, read as −3: 0.47; k = 7, read as −1: 0.14

Folding differs from a simple loss. If a layer keeps only the lowest waves, the result is smoother than the truth, and the coarse waves are right. In folding, the coarse waves themselves are wrong (**pn2**, section 3, shows both faults).

### Records that are too short

The transform assumes that the record is one full period. A ring guarantees this. A recording over time does not. Take a wave with exactly two periods in the record. The transform shows one wave, with $k = 2$. Now let the record end half a period earlier, so that it holds 1.5 periods. There is no wavenumber 1.5 in the list. The transform distributes the wave: sizes of 0.51 at $k = 1$, 0.73 at $k = 2$, 0.28 at $k = 3$, and smaller ones far beyond. This smear is called leakage. It comes from the jump or the kink at the end, where the transform continues the record with its own beginning.

> **Calculation.** A wave with 1.5 periods in the record: cos(2π × 1.5 t), 64 samples over the record 0 to 1, twice the length of each coefficient; k = 1, 2, 3, 4: 0.51, 0.73, 0.28, 0.19; With exactly 2 periods: 1 at k = 2, and 0 elsewhere

The general rule is that the transform of a record of the length $T$ does not separate two waves whose frequencies differ by less than about $1/T$. In ten seconds, two waves that differ by less than about 0.1 per second merge into one peak, however densely they are sampled. This concerns two waves that are present together. The frequency of a single wave, such as the rate of a regular heartbeat, can be found far more precisely by fitting a wave to the record. A record over a whole number of beats avoids the smear for a heartbeat that is perfectly regular. Fading the record softly at both ends lowers the distant part of the smear.

> **Calculation.** One wave of 1.23 per second, fitted to a record of 10 s: 100 samples, size 1, noise with the standard deviation 0.1; Spread of the fitted frequency over 300 trials: 0.0008 per second

### One rule for both descriptions

Spacing and range have now each caused one fault, in the samples over places or times. Section 11 will show a device that records waves and calculates the places from them. There, the same two faults appear with exchanged roles:

|                                 | Coarse spacing                                                  | Short range                                                        |
|:--------------------------------|:----------------------------------------------------------------|:-------------------------------------------------------------------|
| **Record over places or times** | waves fold onto coarser waves (this section)                    | waves are smeared over neighbouring wavenumbers (this section)     |
| **Record over waves**           | places fold onto other places: copies in the image (Section 11) | places are smeared: blur, and ripples at edges (Sections 5 and 11) |

**To remember.** A coarse spacing folds, and a short range blurs. This holds for records of values and for records of waves, with the two descriptions exchanged. Folding onto one other wave or place needs a regular spacing. With irregular points or gaps, the error is spread over many of them.

#### Research: the sum over all folded waves (research level)

For a function with the coefficients $F_m$, sampled at $N$ even points of its period, the calculated coefficients are

$$
c_k = \sum_{m=-\infty}^{\infty}F_{k+mN} .
$$

To see it, insert the series into the definition of $c_k$. The mean over $j$ of $e^{\mathrm{i}(n-k)\theta_j}$ is 1 if $n - k$ is a multiple of $N$, and 0 otherwise. All waves of one family therefore land in the same place. The order of the sums may be exchanged if the sizes $|F_n|$ have a finite sum. On the line instead of the ring, the corresponding statement is known as the Poisson summation formula [Trefethen, FD and spectral methods ch. 2, PROPERTIES OF THE SEMIDISCRETE FOURIER TRANSFORM].

The formula gives the size of the error for a signal without a sharp limit. For $|k| < N/2$, the error of $c_k$ is at most the sum of the sizes of all folded waves. If the coefficients fall quickly, as for a smooth signal, a moderate $N$ makes this error very small. If they fall like $1/|k|$, as for a jump, the sum of the sizes is infinite, this argument gives no bound, and doubling $N$ improves the coefficients only slowly.

With the same formula, the mean over $N$ even points, the trapezoidal rule, gives the exact integral of every wave, except of those whose wavenumber is a multiple of $N$ other than zero. For smooth *periodic* functions, this simple rule is therefore extremely accurate. For a stretch that is not periodic, it has only its usual second order.

## 4. Averages of neighbours

**In short.** Replace each value by a weighted average of itself and its neighbours, with the same weights everywhere. Each wave then keeps its wavenumber and is multiplied by one number. An average over places, a convolution in a network, and a multiplication of waves are therefore one operation in two descriptions. Slopes belong to it too. On a periodic even grid this is exact. At the ends of a grid that is not periodic, the two differ.

### One step of smoothing

Replace each reading by half of itself plus a quarter of each of its two neighbours. At 0° this gives $\tfrac14 \times 9.29 + \tfrac12 \times 15 + \tfrac14 \times 14.95 = 13.56$ °C. The whole ring becomes 13.56, 14.22, 12.41, 10.60, 8.44, 5.78, 5.59, and 9.40 °C. The values are closer together. What happened to the waves?

Take a wave $\cos k\theta$. The mean of its two neighbours, at the distance $h = 45°$ on both sides, is $\cos k\theta \cos kh$: the same wave with a smaller factor. Together with the half of the point itself, the wave is multiplied by

$$
G_k = \tfrac12 + \tfrac12\cos(k\cdot 45°) .
$$

For $k = 0$ to 4 this is 1, 0.85, 0.5, 0.15, and 0. The mean of the ring is kept, slow waves are hardly changed, and the fastest one vanishes. The readings follow without another average: the new ring is $10 + 0.85 \times 5\cos(\theta - 53.1°) + 0.5 \times 2\cos 2\theta$. An operation that treats waves by such factors is called a *filter*, and this one is a low-pass filter, because it lets the low wavenumbers pass.

> **Calculation.** One average of the neighbours: Factors ½ + ½ cos(k × 45°): 1.000, 0.854, 0.500, 0.146, 0.000; At 0° with the waves: 10 + 0.854 × 3 + 0.5 × 2 = 13.56 °C; At 0° with the weights: ¼ × 9.29 + ½ × 15 + ¼ × 14.95 = 13.56 °C

**Figure 4.** Averaging neighbours multiplies each wave by a factor of its own. On the left, the ring before and after. On the right, the factor of each wavenumber. *Try:* change the weight of the two neighbours, and repeat the average several times. With a weight above ¼, the fastest waves change their sign. *Simplified:* only the nearest neighbours take part, both with the same weight.

### The same operation in two descriptions

The general form has one weight $g_m$ for each distance $m$, counted in points:

$$
(g * f)_j = \sum_m g_m\,f_{j-m} .
$$

This is a convolution. The index $j - m$ is counted around the ring. The layers of image networks have this form, with learned weights. (Most programs use $f_{j+m}$, which exchanges left and right and changes nothing else.) The calculation that was made for the cosine works for every wave $e^{\mathrm{i}k\theta}$: one step back by $m$ points multiplies it by $e^{-\mathrm{i}kmh}$, so the whole sum multiplies it by

$$
G_k = \sum_m g_m\,e^{-\mathrm{i}kmh} .
$$

The statement that a convolution of places is a multiplication of waves is the convolution theorem. It has two practical sides. First, a wide average over thousands of points becomes cheap: transform, multiply, and transform back. Second, one sees what a layer does. The numbers $G_k$ tell which waves it removes, strengthens, or delays.

They also tell which averages can be undone. Dividing by $G_k$ would restore each wave, but it multiplies the noise at $k = 3$ by 6.8, and the wave $k = 4$ is lost, since its factor is zero. **M1**, section 6, treats the same difficulty for heat that is calculated backwards.

> **Calculation.** Undoing the average: k = 3: 1 ÷ 0.146 = 6.8; k = 4: the factor is 0, and no division is possible

A Fourier layer goes one way further. It does not learn the weights $g_m$ but the factors $G_k$ themselves, for the lowest wavenumbers, and it sets the other factors to zero. For a real output, the factors at $k$ and $-k$ have to be conjugate, that is, equally long with opposite angles. Section 8 returns to it.

**To remember.** An average with the same weights at every place multiplies each wave by one number. A convolution layer learns the weights, and a Fourier layer learns these numbers.

### Slopes as factors

The slope of $e^{\mathrm{i}k\theta}$ is $\mathrm{i}k\,e^{\mathrm{i}k\theta}$, and a second derivative multiplies by $-k^2$. Differential equations with constant coefficients on a ring thus become ordinary equations for each wave, one after the other. Conduction in the cooling ring is an example, and Section 6 solves it in one line.

On a grid, the slope is often calculated from the two neighbours: the difference of their values, divided by their distance. This *central difference* is also a weighted sum, so it has a factor too. Compared with the exact $\mathrm{i}k$, it is smaller by $\sin(kh)/(kh)$. On eight points these shares are 0.90 for $k = 1$, 0.64 for $k = 2$, 0.30 for $k = 3$, and 0 for $k = 4$. The formula underestimates the slope of every wave on the grid, and the finest one appears flat.

> **Calculation.** Slope from the two neighbours, h = 45° = 0.785: Share of the true slope: sin(kh) ÷ (kh); k = 1, 2, 3, 4: 0.90, 0.64, 0.30, 0.00

The alternative is to transform, multiply by $\mathrm{i}k$, and transform back. This spectral differentiation is exact for every wave below the limit $N/2$. The difference is large for smooth functions. We calculated the slope of $e^{\sin\theta}$, which contains all waves with quickly falling sizes:

| Points | Largest error, central difference | Largest error, with waves |
|-------:|----------------------------------:|--------------------------:|
|      8 |                              0.34 |                    0.0043 |
|     16 |                             0.094 |                0.00000018 |
|     32 |                             0.026 |               below 10⁻¹³ |

Each doubling divides the first error by about four, and the second one soon vanishes in the rounding errors. This holds for functions that are smooth *and* periodic, on even points. At a jump, the order is often reversed, since an edge disturbs all waves and thereby all points.

> **Calculation.** Slope of exp(sin θ) in two ways: Largest error at the grid points, compared with the exact slope cos θ × exp(sin θ); Central difference: 0.34, 0.094, 0.026 for 8, 16, and 32 points; With waves: 0.0043 and 1.8 × 10⁻⁷ for 8 and 16 points, then only rounding errors; The wave k = N/2 is left out of the slope

Noise can reverse the order too, because the factor $\mathrm{i}k$ strengthens the finest waves most, and the difference of neighbours suppresses them. On 32 points, noise with a standard deviation of 0.01 is enough: the largest error is then 0.20 with waves and 0.09 with differences.

> **Calculation.** Slope of exp(sin θ) from 32 noisy points: Noise with the standard deviation 0.01, mean of the largest error over 2,000 trials; With waves: 0.20; Central difference: 0.09; Without noise: below 10⁻¹³ and 0.026

**To remember.** For smooth periodic fields that an even grid resolves, and with little noise, slopes calculated with waves are far more accurate than differences of neighbours. At jumps, with noise, and at the ends of a stretch that is not periodic, this advantage can be lost.

When the grid has ends

A multiplication of waves always continues the grid periodically, so that the right end becomes the neighbour of the left one. For a ring this is correct. On a stretch of an artery, the blood at the outlet then influences the inlet.

Two remedies are common. One adds points with the value zero behind the end, at least as many as the average reaches, and discards them afterwards. The average is then the same as a sum that treats everything outside as zero. This is called zero padding. The other uses another family of waves that fits the ends: sines if the value at both ends is zero, and cosines if the slope is zero. **M9**, section 9, treats such families.

Zero padding removes the false neighbours. It does not make the record periodic, and the step from the last value to zero is a new edge.

The same problem occurs in an ordinary convolution layer, where the program has to invent values outside the image. Near the edges, such a layer does something else than in the middle.

Weights that change with the place

If the weights depend on the place, a wave does not stay a single wave. This can be seen from the simplest case, a multiplication by a fixed function $a(\theta)$. If $a$ is itself a wave with the wavenumber 1, it turns a wave $k$ into waves $k+1$ and $k-1$.

A conductivity that varies around the ring, or an obstacle in a flow, therefore mixes waves. The equation no longer splits into separate equations. A Fourier layer alone cannot describe this, because its factors are the same everywhere. The second path of such networks, which multiplies the values at each place by one learned matrix, cannot do it either: the matrix is the same at every place, so this path keeps the waves that the Fourier layer drops and mixes none. A mixing that depends on the place comes from the nonlinear steps, if the network also receives something that marks the place, such as the conductivity as a second input. Without it, every step treats all places alike, and so does the whole network. A layer that is cut to a complicated domain loses the simple picture as well (**t2**, section 5).

## 5. Signals that need many waves

**In short.** Products and other nonlinear steps create waves that were not in the signal. A square doubles the largest wavenumber, and a kink or an edge needs infinitely many waves. If a grid cannot hold the new waves, they fold onto coarse ones. If an edge is described by a limited number of waves, ripples appear beside it, and the highest one does not fall below about 9% of the jump, however many waves are used. In smooth periodic signals, the sizes of the waves finally fall quickly.

### A product makes new waves

Square the wave $\cos 3\theta$. The result is $\tfrac12 + \tfrac12\cos 6\theta$: a mean and a wave with six periods. The wave $k = 3$ itself has disappeared. In general, the product of two waves $k$ and $m$ contains the wavenumbers $k + m$ and $k - m$. This is visible from the arrows, since a product adds their angles.

On the eight points of the ring, $k = 6$ is read as $-2$. The square, calculated point by point, looks like $\tfrac12 + \tfrac12\cos 2\theta$. Each of the eight values is correct. The wave that one sees between them is wrong, and so is everything that is calculated from it afterwards, such as a slope.

> **Calculation.** The square of cos 3θ on eight points: cos² 3θ = ½ + ½ cos 6θ; 6 is read as 6 − 8 = −2; Transform of the eight squares: 0.5 at k = 0, and 0.5 for the wave cos 2θ

The equations of flow contain a product, the velocity times its own slope. Each step of a simulation with waves therefore creates wavenumbers up to twice the largest one. Networks do the same with their activation functions. A smooth activation creates a long and quickly falling row of waves. The function ReLU replaces negative values by zero. It creates a kink wherever the signal crosses zero, and with it waves without any upper limit. After such a step, no finite limit of the band is kept [Bartolucci et al. 2023, Section 4 Examples, ‘Fourier Neural Operators (FNO)’]. Section 9 returns to what this means for two grids.

**To remember.** A linear filter changes the sizes and delays of waves and creates none. A product or an activation can create new ones, and if the grid cannot hold them, they appear as coarser waves that are not there.

How many points a product needs

For a product of two signals with wavenumbers up to $K$, the needed number of points depends on what should be correct.

| Aim                                     | Points   | Reason                                                            |
|:----------------------------------------|:---------|:------------------------------------------------------------------|
| Each factor alone                       | $N > 2K$ | Section 3                                                         |
| The whole product                       | $N > 4K$ | its waves reach $2K$                                          |
| The waves of the product up to $K$ | $N > 3K$ | the wave $2K$ may fold, but not further down than to $K + 1$ |

The last row is used in simulations of flow. In each step the program fills up the list of waves with zeros until it has more than $3K$ points, multiplies there, and keeps only the waves up to $K$. Seen from the other side, one uses only the lowest two thirds of the waves that the grid can hold, and the method is known as the two-thirds rule. It is exact for products of two factors. For three factors and for activation functions the limits are others, and for a kink no limit is sufficient.

With $K = 6$, as in the pressure wave of **pn2**, the square needs more than 24 points if all its waves should be read, and more than 18 if only the waves up to 6 matter.

> **Calculation.** Points for the square of a signal with K = 6: All waves of the square: more than 4 × 6 = 24 points; Only the waves up to 6 correct: more than 3 × 6 = 18 points, because 12 − N has to lie below −6

### An edge described by waves

Let one half of the ring have 14 °C and the other half 6 °C. The mean is 10 °C, and there are two edges. The waves of this signal are known:

$$
f(\theta) = 10 + \frac{16}{\pi}\left(\sin\theta + \frac{\sin 3\theta}{3} + \frac{\sin 5\theta}{5} + \dots\right) .
$$

The sizes are 5.1, 1.7, 1.0, 0.7 °C, and so on. They fall like $1/k$, which is very slow. Now stop after the wave $k = 7$. The sum rises at the edge, shoots over the 14 °C to 14.74 °C, and then swings around the true value. With waves up to 31, the swings are narrower and closer to the edge. Their highest point is still 14.72 °C.

> **Calculation.** Waves of the half-hot ring: Half of the jump is 4 °C, and the sizes are 4 × 4 ÷ (πk) for odd k; k = 1, 3, 5, 7: 5.09, 1.70, 1.02, 0.73 °C

> **Calculation.** Highest point of the sum of waves: The highest point of the sum up to K lies at 180° ÷ (K + 1) from the edge; K = 7, at 22.5°: 14.74 °C; K = 31, at 5.6°: 14.72 °C; K = 101, at 1.8°: 14.72 °C

**Figure 5.** More waves narrow the overshoot at an edge and do not remove it. The dashed line is the ring with a hot and a cold half, and the curve is the sum of its waves up to the chosen number. *Try:* raise the number of waves and watch the highest point, then choose the kink instead of the edge. *Simplified:* the edge is perfectly sharp, and there is no noise.

This is the Gibbs phenomenon. The overshoot tends to almost 9% of the jump [Osgood, EE 261 notes, Section 1.14.3 Convergence if it's not continuous?], on each side. The mean square of the error still becomes smaller, because the swings cover less and less of the ring. Which of the two measures matters depends on the question. For a threshold, or for a wall at which the velocity has to be zero, the largest error counts.

The cause is not a faulty sum. A finite number of smooth waves cannot jump, and keeping all waves up to a limit with full strength while dropping the rest is itself a sharp edge in the list of waves. If the sizes are lowered gradually towards the limit, the ripples shrink, and the edge becomes wider. One has to choose between blur and ripples. In an image of a scanner, both are seen at the walls of vessels.

### Smoothness and the decay of the waves

The same calculation shows what smoothness is worth. For a signal with edges, the sizes of the waves fall like $1/k$. If the signal has no edge but a kink, as in the temperature at a place where two metals meet, they fall like $1/k^2$. Each further derivative that is continuous gains at least about one more power of $k$. For a signal such as $e^{\sin\theta}$, which has all derivatives and no singular point nearby, the sizes fall even faster than any power. These are statements on very fine waves. How many waves a signal needs also depends on the width of its details. A smooth peak with a width of 10° needs the waves up to 28 for an error below 5% of its height, and a triangle with two kinks only those up to 3.

> **Calculation.** Waves for a largest error below 5% of the height: Smooth peak exp(200 (cos θ − 1)), 9.5° wide at half of its height: up to k = 28; Triangle that rises and falls once per turn: up to k = 3

One can turn this around and read the spectrum of a signal. A slow decrease points to edges, kinks, or noise, because noise that is independent from sample to sample has waves of all wavenumbers with equal strength on average. A spectrum that is still large near $N/2$ is a warning that the grid may be too coarse. A spectrum that is small there is no proof that the grid is fine enough. The ring with the ripple $\cos 7\theta$ of Section 3 shows nothing near $N/2$, because the ripple has been folded onto $k = 1$. Knowledge about the signal settles this, and a clearly finer grid usually shows it.

**To remember.** The smoother a periodic signal, the faster its finest waves fade. How many waves are needed also depends on the width of its details. Edges need infinitely many, and any sharp limit in the waves leaves ripples of about 9% of the jump.

#### Research: the overshoot and the rates of decay (research level)

**Decay.** Integrate the coefficient $\frac{1}{2\pi}\int f e^{-\mathrm{i}k\theta}d\theta$ by parts on each smooth piece of $f$. Each jump of height $J$ at the place $\theta_0$ contributes $J e^{-\mathrm{i}k\theta_0}/(2\pi\mathrm{i}k)$. The rest is $1/(\mathrm{i}k)$ times the coefficient of the slope. If $f$ has no jump, the first contribution is missing, and the same step is applied to the slope. A function whose first jump occurs in the $p$-th derivative therefore has coefficients that fall like $|k|^{-(p+1)}$. If $f$ can be continued into the complex plane up to a distance $a$ from the real line and is bounded there, moving the path of integration gives $|c_k| \le M e^{-a|k|}$, where $M$ is the bound.

**Overshoot.** Near the edge, the sum up to the odd number $K$ has the slope $\frac{16}{\pi}\sum\cos k\theta$ over odd $k$, which equals $\frac{8}{\pi}\sin((K+1)\theta)/\sin\theta$. Its first zero, and with it the highest point, lies at $\theta = \pi/(K+1)$. There the sum tends to

$$
10 + \frac{8}{\pi}\int_0^{\pi}\frac{\sin s}{s}\,ds = 10 + 4 \times 1.179 ,
$$

that is, 14.716 °C. The value above 14 is 0.716 °C, or 8.9% of the jump of 8 °C. It does not depend on $K$, which only sets the place. The value 1.179 is often quoted as an overshoot of 18%. It is then compared with half of the jump.

> **Calculation.** Limit of the highest point: Integral of sin(s)/s from 0 to π: 1.8519; × 2/π = 1.179; 10 + 4 × 1.179 = 14.716 °C; Above the edge: 0.716 ÷ 8 = 8.9% of the jump

## 6. Waves in time and in space

**In short.** A signal over time is split into waves in the same way as a signal over places, with the frequency in place of the wavenumber. If a pattern moves past a fixed sensor without changing, the two are linked: the frequency is the speed multiplied by the waves per metre. For the pulse in an artery this turns beats per second into wavelengths. In other processes, such as conduction, a pattern does not travel, and its waves fade at a rate that depends on their wavelength.

### A ring that turns

Let the ring turn slowly, once in 10 seconds, without changing its temperature. A single thermometer that stands still beside it now records a signal over time. The wave with one period per turn passes once in 10 seconds, with 0.1 periods per second. The wave with two periods per turn passes twice, with 0.2 periods per second. The recording in time is the ring in space, read by one sensor.

The number of periods per second is the *frequency*, written $\nu$, with the unit hertz (Hz). The link between both descriptions contains only the speed $c$ of the pattern and the number of periods per metre $k_x$:

$$
\nu = c\,k_x = \frac{c}{\lambda} ,
$$

where $\lambda$ is the wavelength. The circumference of the ring is 0.31 m, so the first wave has 3.2 periods per metre, and the surface moves with 3.1 cm per second. The product is 0.1 per second, as expected.

> **Calculation.** The turning ring: Circumference: 2π × 0.05 m = 0.314 m; Periods per metre for k = 1: 1 ÷ 0.314 = 3.18; Speed: 0.314 m ÷ 10 s = 3.1 cm/s; Product: 0.0314 × 3.18 = 0.1 per second

**Figure 6.** A travelling wave is a wave in space and in time, linked by its speed. Above, the wave along an artery at one moment. Below, what a fixed sensor in the middle records over time. *Try:* raise the speed and watch the wavelength, then switch to the wave that fades in place. *Simplified:* one harmonic, a long straight vessel without reflections, and a speed that does not depend on the frequency.

### The heartbeat along an artery

The pressure in an artery repeats with each beat, 1.2 times per second in the lectures on the heart and the vessels. Its waves therefore have the frequencies 1.2, 2.4, 3.6 per second, and so on, and are called harmonics. About six to ten of them describe the main features of the pressure wave (**cm1**). The pulse travels along the wall much faster than the blood. For the aorta of a young adult, the lectures on the vessels use the round value of 5 m/s (**cm3**, section 3). The first harmonic then has a wavelength of 4.2 m, more than the length of the body. The tenth has 0.42 m.

> **Calculation.** Wavelengths of the pulse: First harmonic: 5 m/s ÷ 1.2 per second = 4.2 m; Tenth harmonic: 5 ÷ 12 = 0.42 m; A piece of 5 cm: 0.05 ÷ 0.42 = 0.12, an eighth of the wavelength

These two numbers help to decide how the artery may be modelled. In a piece of 5 cm, the pressure of the first harmonic is almost in step everywhere, and for the tenth harmonic the piece is an eighth of a wavelength. Over the whole arterial tree, the delays matter, and with them the waves that return from the branches (**cm3**).

**To remember.** For a pattern that travels without changing, the frequency is the speed times the number of periods per metre. The same heartbeat is thus long or short compared with a vessel, depending on the harmonic.

The time step of a flow measurement

A measurement over time obeys the rule of Section 3, so that its time step decides which harmonics it can hold.

A time step that experts recommend for measuring flow in the heart and the large vessels with magnetic resonance is below 40 ms [Dyverfeldt et al. 2015, Scan parameters]. Samples every 40 ms hold frequencies below 12.5 per second, and with 1.2 beats per second this includes the tenth harmonic, at 12 per second, and no more. This is our comparison, and the recommendation does not give it as a reason.

> **Calculation.** Frequencies that a time step of 40 ms can hold: 1 ÷ 0.04 s = 25 samples per second; Half of it: 12.5 per second; Harmonics of 1.2 per second: 10.4, so the tenth (12 per second) still fits

### Waves that fade in place

Not every wave travels. Let the ring stand still, and let its heat spread along the steel. For one wave, conduction is a multiplication by $-k^2$ (Section 4), and the wave fades exponentially:

$$
c_k(t) = c_k(0)\,e^{-k^2t/\tau}, \qquad \tau = \frac{r^2}{a} .
$$

Here $r$ is the radius, and $a$ is the diffusivity of the steel, the rate at which differences of temperature spread. With the values of M1 the time $\tau$ is 200 seconds. After 139 seconds, the wave $k = 1$ has fallen to one half, from 5 to 2.5 °C. The wave $k = 2$ has fallen to one sixteenth, from 2 to 0.125 °C. The mean is still 10 °C, because no heat leaves the ring. The peaks stay where they are. A fixed sensor sees no oscillation, only a slow approach to the mean.

> **Calculation.** Time constant of the ring: Diffusivity: 50 W/(m K) ÷ 4,000,000 J/(m³ K) = 1.25 × 10⁻⁵ m²/s; (0.05 m)² ÷ 1.25 × 10⁻⁵ m²/s = 200 s

> **Calculation.** The ring 139 seconds later: 200 s × ln 2 = 139 s; k = 1: 5 × ½ = 2.5 °C; k = 2: exp(−4 × ln 2) = 1/16, so 2 ÷ 16 = 0.125 °C

Two kinds of waves have now appeared, and the equation decides between them. In transport and in elastic walls, patterns travel. In conduction and diffusion, they fade, the fine ones first. Blood flow contains both. Close to the wall of an artery, a wave in time is joined to a layer in space whose thickness depends on the frequency. **M5**, section 7, derives it with the complex numbers of Section 1.

**To remember.** Conduction fades fine waves much faster than coarse ones, by the factor $k^2$ in the exponent. This is why it blurs, and why running it backwards fails.

Pulses that change their shape

A pulse consists of many waves, and it keeps its shape only if all of them travel at the same speed and are damped equally.

In an equation where the speed depends on the wavelength, the waves of a pulse separate on the way, and the pulse spreads. This is called dispersion. Waves on deep water behave in this way, and so does, to some degree, the pulse in an artery, where friction at the wall delays the low harmonics more than the high ones. The relation between the frequency and the wavenumber of an equation is called its dispersion relation. For transport with the speed $c$ it is $\nu = ck_x$. For conduction the frequency is imaginary, which stands for a wave that fades.

A grid can create false dispersion. The central difference of Section 4 makes fine waves too slow, because it underestimates their slope. A transported edge then leaves ripples behind it that the equation does not contain. Central differences have a second fault, a zigzag that appears also in a steady flow (**M2**, section 3, and **cm8**, section 1).

## 7. Networks of points

**In short.** The points of a mesh in an artery have no even grid and no order, only neighbours. Two ideas of the ring survive. First, such a network has waves of its own, from slow to fast, which belong to its connections. Second, heat can still be exchanged between neighbours. If what leaves one point arrives at the other, the total is kept. If, in addition, heat only flows from warm to cold points and each step is small enough, no point becomes warmer than the warmest or colder than the coldest one before the step. A learned network keeps these properties only if its rule is built that way.

### Points and connections

A *graph* is a list of points and a list of connections between pairs of them. The ring is a graph with eight points and eight connections. The surface of an artery, covered with triangles, is another one, and so are the atoms of a molecule or the vessels of an organ. Each connection between two points $i$ and $j$ can have a strength $w_{ij}$, a number that is not negative and is the same in both directions.

On such a network there is no “one step to the right”, so an average with fixed weights for each direction cannot be defined. What exists everywhere is the difference to the neighbours. The sum of these differences is called the graph Laplacian:

$$
(Lu)_i = \sum_j w_{ij}\,(u_i - u_j) .
$$

It is positive where a point lies above the weighted mean of its neighbours, and negative where it lies below. On the ring, with all strengths equal to 1, the first thermometer gives $2 \times 15 - 14.95 - 9.29 = 5.76$ °C. This is the negative second difference of a grid, and for the ring, $L$ and the second derivative say the same except for the sign and the square of the distance.

### Waves of a network

A wave on the ring has a special property. If $L$ is applied to it, the result is the same wave, multiplied by a number: $2 - 2\cos(k\cdot 45°)$, that is 0, 0.59, 2, 3.41, and 4 for $k = 0$ to 4. Patterns with this property are called eigenvectors, and the numbers eigenvalues. They exist for every graph with equal strengths in both directions. They are as many as the points, they can be chosen perpendicular to each other like the waves of the ring, and they can therefore replace the waves. Writing a signal as a sum of these patterns [Shuman et al. 2012, II-C A Graph Fourier Transform and Notion of Frequency] is called the graph Fourier transform.

> **Calculation.** The ring as a network: Two neighbours give 2 cos kθ − cos k(θ + 45°) − cos k(θ − 45°) = (2 − 2 cos(k × 45°)) cos kθ; k = 0 to 4: 0.00, 0.59, 2.00, 3.41, 4.00; At 0°: 2 × 15 − 14.95 − 9.29 = 5.76 °C

The eigenvalue takes the place of the wavenumber. To see why, multiply $Lu$ by $u$ and add over all points. The result is

$$
\sum_i u_i(Lu)_i = \sum_{\text{connections}} w_{ij}\,(u_i - u_j)^2 .
$$

Each connection enters once. The sum is small if neighbours have similar values, or if they differ only across weak connections. For an eigenvector of length 1, it is the eigenvalue. Small eigenvalues therefore belong to patterns that vary slowly along the connections [Shuman et al. 2012, II-C A Graph Fourier Transform and Notion of Frequency]. The smallest eigenvalue is 0 and belongs to the constant. If the graph consists of separate parts, the eigenvalue 0 occurs once for each part [Luxburg 2007, Section 3.1 The unnormalized graph Laplacian]. This is a test for a mesh that has accidentally fallen into separate parts.

**Figure 7.** The slow waves of a network of points vary little along its connections. The network is a small branching vessel with 13 points. The signs and the strength of the colours show the values. *Try:* go through the patterns from the smallest eigenvalue to the largest, and look at which places the sign changes. *Simplified:* all connections have the same strength, and the widths and lengths of the vessel play no role.

These waves belong to one network. Factors that were learned for the waves of one artery have no meaning on another one without further work, because the two sets of waves do not correspond to each other.

**To remember.** Every network of points with symmetric connections has its own waves. Small eigenvalues belong to patterns that change little along strong connections. The waves of two different networks cannot be compared one by one.

Waves of a network that are not unique

Even on one network, the waves are not determined completely, and this matters as soon as another network reads them as an input.

The sign of each wave is arbitrary, since a pattern and its negative solve the same equation, and a network that reads the patterns has to cope with this [Dwivedi et al. 2020, E.1 Laplacian Positional Encodings, ‘E.1.4 Challenges with using Laplacian eigenvectors’]. If two patterns have the same eigenvalue, every mixture of them is equally valid, as with the cosine and the sine on the ring. Two programs can therefore return different waves for the same mesh, and both are right.

### Exchange that loses nothing

Now let neighbours exchange heat. In one step, each point changes by a share $\alpha$ of the differences to its neighbours:

$$
u_i^\text{new} = u_i - \alpha\,(Lu)_i = u_i + \alpha\sum_j w_{ij}(u_j - u_i) .
$$

On the ring with $\alpha = ¼$, this is exactly the average of Section 4, and for our steel ring it corresponds to a step of 31 seconds. The average was a step of conduction.

> **Calculation.** The average as a step of conduction: Distance: 0.314 m ÷ 8 = 3.93 cm; Step: 0.25 × (0.0393 m)² ÷ 1.25 × 10⁻⁵ m²/s = 31 s; True factor of k = 1 after this time: exp(−31 ÷ 200) = 0.857, and the average gives 0.854

Look at a single connection. The point $i$ receives $\alpha w_{ij}(u_j - u_i)$, and the point $j$ receives the same amount with the opposite sign. What leaves one point arrives at the other. The sum over all points therefore does not change, whatever the graph looks like, whatever the strengths are, and also if the exchanged amount is calculated by a neural network. What counts is only that it is *equal and opposite*. In the lecture on hard constraints, a network for the heart is built in this way (**pn4**, section 7).

On a mesh, the cells usually have different sizes. The exchanged heat is then divided by the size of each cell. What is conserved is the heat, the sum of temperature times size, and not the sum of the temperatures.

**To remember.** A total is conserved if what leaves one point arrives at its neighbour, for each connection separately. On points of different size, the conserved quantity is the sum weighted with their volumes or capacities.

### No new extremes

Conservation is not enough for a sensible result. Start with a ring in which one point has 10 °C and all others 0 °C. The next step depends on $\alpha$:

| Share $\alpha$ | Hot point after one step | Its two neighbours | Largest and smallest value after ten steps |
|:---------------|-------------------------:|-------------------:|:-------------------------------------------|
| 0.25           |                     5 °C |             2.5 °C | 1.8 and 0.7 °C                             |
| 0.4            |                     2 °C |               4 °C | 1.4 and 1.1 °C                             |
| 0.6            |                    −2 °C |               6 °C | 41 and −38 °C                              |

In each row, the sum is 10 °C at any time. With 0.6, the hot point gives away more than it has. It becomes colder than everything around it, and the next steps amplify this.

> **Calculation.** One hot point and three steps: α = 0.25: after one step 10 × (1 − 2 × 0.25) = 5 °C, neighbours 10 × 0.25 = 2.50 °C, after ten steps 0.7 to 1.8 °C; α = 0.4: after one step 10 × (1 − 2 × 0.4) = 2 °C, neighbours 10 × 0.4 = 4 °C, after ten steps 1.1 to 1.4 °C; α = 0.6: after one step 10 × (1 − 2 × 0.6) = −2 °C, neighbours 10 × 0.6 = 6 °C, after ten steps −37.7 to 41.5 °C; Sum after ten steps: 10 °C in each case

The condition can be read from the formula. The new value of a point consists of the share $1 - \alpha\sum_j w_{ij}$ of its old value and the shares $\alpha w_{ij}$ of its neighbours. These shares add up to 1. If none of them is negative, the new value is a weighted mean, and a mean lies between the smallest and the largest of its parts. This is the case if

$$
\alpha\,d_\text{max} \le 1, \qquad d_i = \sum_j w_{ij} ,
$$

where $d_\text{max}$ is the largest sum of strengths at one point, called its *degree*. On the ring $d_i = 2$, and the limit is $\alpha = ½$. On a mesh, the point with the most and strongest connections sets the limit for all. If the cells have different sizes, a single small cell can set it (see the box below). The statement that a step creates no value outside the old range is called a discrete maximum principle. It matters for concentrations and absolute temperatures, where negative values have no meaning.

**Figure 8.** A large step conserves the total and still produces new extremes. One point of the ring starts with 10 °C. The bars show the eight points after the chosen number of steps. *Try:* raise the share of the exchange above 0.5 and add steps one by one. *Simplified:* equal points, equal connections, and the same share everywhere.

The condition is sufficient for every start. A step is called *stable* if errors do not grow without limit. This requires less, and a stable step can still create a new extreme. “Stable” and “no new extremes” are two different promises.

**To remember.** If each new value is a weighted mean of old ones, no step creates a new extreme. For the plain exchange between points of equal size, this holds as long as the share times the largest degree is at most 1. Stability alone promises less.

Cells of different size

If the cells have different sizes, the exchanged amount is divided by the size of the receiving cell, and both guarantees take another form.

With the volumes $V_i$, the step is

$$
u_i^\text{new} = u_i + \frac{\alpha}{V_i}\sum_j w_{ij}(u_j - u_i) .
$$

The conserved quantity is $\sum_iV_iu_i$. The new value is a weighted mean if $\alpha\,d_i \le V_i$ at every point.

Let the hot point of the ring have half the size of the others, and let $\alpha = 0.3$. For equal points this step is allowed, since $0.3 \times 2 = 0.6$ is below 1. But 0.6 is more than the size 0.5, and the hot point falls from 10 to −2 °C, while its neighbours rise to 3 °C. The heat is conserved all the same.

> **Calculation.** A hot point of half the size, α = 0.3: Hot point: 10 × (1 − 0.6 ÷ 0.5) = −2 °C, neighbours 10 × 0.3 = 3 °C; Heat before: 0.5 × 10 = 5; Heat after: 0.5 × (−2) + 2 × 3 = 5

A stable step that creates a new extreme

A point with four neighbours shows the difference between the two promises in numbers.

Errors do not grow without limit if $\alpha$ times the largest eigenvalue of $L$ is at most 2. For the ring, this gives the same limit as the condition on the degree, ½. For a point with four neighbours that are not connected to each other, the largest eigenvalue is 5, and steps up to 0.4 are stable. Yet already at 0.3, the centre falls from 10 to −2 °C in the first step.

> **Calculation.** A point with four neighbours: Largest eigenvalue: 4 + 1 = 5, with the centre against all others; Stable up to 2 ÷ 5 = 0.4; α = 0.3: centre 10 × (1 − 4 × 0.3) = −2 °C, neighbours 3 °C

### Learned exchange between points

In a graph neural network, each point collects messages from its neighbours and calculates a new value from them (**t10**, section 2). The messages are arbitrary functions of both points. This gives freedom and takes both guarantees away. The message from $i$ to $j$ is in general not the opposite of the message from $j$ to $i$, so nothing is conserved. The new value is not a mean, so new extremes are possible.

Each guarantee can be built in. For the total, calculate one message per connection and use it with both signs. For the range, let the network choose weights that are not negative and add up to 1 at each receiving point. For points of equal size, both together follow from a symmetric strength $w_{ij}$ that is not negative, learned or not, with a step that obeys the condition above. Neither guarantee says that the exchanged amounts are right. A network whose strengths are all zero satisfies both.

A second limit concerns the reach. One step carries information to the direct neighbours only. On a mesh with a spacing of 0.5 mm, a pressure at the inlet needs 200 steps to reach a point 10 cm away. A finer mesh needs more steps, and the rule that was learned for the old spacing in general no longer fits.

> **Calculation.** Reach of the exchange: 100 mm ÷ 0.5 mm = 200 steps

Variants of the Laplacian: degrees, angles, and areas

Three variants of the matrix $L$ are in use, and they have different waves and different conserved quantities.

- **Divided by the degree.** Dividing each row by $d_i$ gives the difference between a point and the mean of its neighbours. Its largest eigenvalue is at most 2 [Shuman et al. 2012, II-F Other Graph Matrices] on every graph, which makes steps easy to choose. It conserves the sum weighted with the degrees, and not the plain sum. A symmetric form with $\sqrt{d_id_j}$ has the same eigenvalues, and its wave for the eigenvalue 0 is not constant but proportional to $\sqrt{d_i}$.
- **With angles.** On a surface made of triangles, equal strengths do not know how long and wide the triangles are. Strengths from the cotangents of the two angles opposite to each edge [Bronstein et al. 2021, Section 4.6 Geometric graphs andMeshes] do. Together with the areas around the points, they approximate the second derivatives on the curved surface. If the two angles add up to more than 180°, the strength becomes negative, and the guarantee against new extremes is lost.
- **With areas or volumes.** The exchange is divided by the size of the cell, as in the box above. The waves are then perpendicular to each other in the sum weighted with the sizes.

Before the spectra of two studies are compared, one has to know which variant was used.

Steps without a limit

An implicit step calculates the exchange with the new, still unknown values, and creates no new extremes for any length of the step.

The equation is $u^\text{new} + \alpha Lu^\text{new} = u$. Consider the point where $u^\text{new}$ is largest. There, $Lu^\text{new}$ is not negative, so $u^\text{new} \le u$ at this point. The largest new value is at most the largest old one, and the same argument holds for the smallest. The sum is conserved too. With $\alpha = 1$, twice the explicit limit, the hot point of the example falls from 10 to 4.5 °C, and its neighbours reach 1.7 °C. The price is a system of equations in each step, which **M2**, section 4, explains. The result is stable and free of new extremes, and for long steps it is not accurate.

> **Calculation.** An implicit step with α = 1: Each wave is divided by 1 + 2 − 2 cos(k × 45°); Factors: 1.000, 0.631, 0.333, 0.227, 0.200; Hot point: 4.5 °C, neighbours 1.7 °C, and the smallest value is 0.19 °C; Sum: 10 °C

The mean of an explicit and an implicit step, known from the same lecture, never explodes here. It can still create new extremes, and its condition for this is stricter than that for stability [Rees, NSDE lecture 16, Discrete maximum principle].

#### Research: the statements on exchange with their proofs (research level)

Let $w_{ij} = w_{ji} \ge 0$, and let $L = D - W$ with the diagonal matrix $D$ of the degrees.

**Energy.** $u^\top Lu = \sum_i d_iu_i^2 - \sum_{ij}w_{ij}u_iu_j = \frac12\sum_{ij}w_{ij}(u_i - u_j)^2 \ge 0$. The matrix is symmetric, so its eigenvalues are real and it has an orthonormal basis of eigenvectors. All eigenvalues are at least zero. $u^\top Lu = 0$ holds only if $u$ is constant on each connected part.

**Upper limit.** From $(u_i - u_j)^2 \le 2u_i^2 + 2u_j^2$ it follows that $u^\top Lu \le 2\sum_id_iu_i^2$, hence $\lambda_\text{max} \le 2d_\text{max}$.

**Total.** The columns of $L$ sum to zero, so $\mathbf 1^\top(I - \alpha L)u = \mathbf 1^\top u$.

**Extremes and stability.** For $\alpha d_\text{max} \le 1$, the matrix $I - \alpha L$ has no negative entries and its rows sum to 1. Each new value is a convex combination of old ones. By the upper limit, this also gives $\alpha\lambda_\text{max} \le 2$, so that every eigenvector is multiplied by a number between −1 and 1. The reverse is wrong, as the point with four neighbours shows (box above): $d_\text{max} = 4$ and $\lambda_\text{max} = 5$ leave the interval $¼ < \alpha \le 0.4$.

**Is the first condition necessary?** If $\alpha d_i > 1$ at one point, start with 1 at this point and 0 elsewhere. The new value there is $1 - \alpha d_i < 0$. For the explicit step and arbitrary starts, the condition is therefore sharp. For one given smooth start, a larger step can happen to create no new extreme.

## 8. Operators as weighted sums

**In short.** An operator takes a whole function and returns a whole function, for instance the temperature of a ring now and the temperature two minutes later. A linear operator of this kind can often be written as a weighted sum: each output value collects the input from all places, with a weight that depends on both places. Fourier layers, graph layers, DeepONet, and attention are different ways to write and to learn these weights. They differ in the operators that they describe with few numbers.

### One operator, written out

An ordinary function takes numbers and returns numbers. An operator takes a function and returns a function. “The temperature along the ring now” is a function. So is “the temperature 139 seconds later”. The rule that leads from one to the other is an operator, and this rule exists for every start. To learn it once and use it for many starts is the aim of a *neural operator*. The lecture **pn2** treats these networks. Here, the question is what they have in common.

For the ring, Section 6 gives the rule in waves: multiply the wave $k$ by $2^{-k^2}$, that is, by 1, ½, and 1/16 for $k = 0$, 1, and 2. Written in places, the same rule is an average around the ring with the weights

$$
0.27,\quad 0.21,\quad 0.11,\quad 0.04,\quad 0.02
$$

for the distances 0°, 45°, 90°, 135°, and 180°. Every distance except the first and the last occurs twice, and the weights add up to 1. At 0°, the average of the eight readings gives 11.63 °C, the same value as the waves: $10 + 1.5 + 0.125$.

> **Calculation.** Conduction over 139 s as an average: Weights: (1 + 2 × (½ cos θ + 1/16 cos 2θ + 1/512 cos 3θ + …)) ÷ 8; At 0°, 45°, 90°, 135°, 180°: 0.266, 0.213, 0.109, 0.037, 0.015; Average of the readings at 0°: 11.625 °C; With the waves: 10 + 3 ÷ 2 + 2 ÷ 16 = 11.625 °C

For functions instead of samples, the sum becomes an integral:

$$
u(x) = \int \kappa(x, y)\,v(y)\,dy .
$$

Here $v$ is the input, $u$ the output, and $\kappa(x, y)$ the weight with which the place $y$ acts on the place $x$. This weight is called the kernel (integral-operator kernel). On points, the integral has to be replaced by a sum, and each point needs a share of the domain, the length, area, or volume $\Delta y_j$ for which it stands:

$$
u(x) \approx \sum_j \kappa(x, y_j)\,v(y_j)\,\Delta y_j .
$$

This is the linear part of a neural operator [Azizzadenesheli et al. 2023, Section 2.2 Formulation] in the general definition. A network alternates such sums with nonlinear steps at each place.

**To remember.** A layer of a neural operator is a weighted sum over places. Its two ingredients are the kernel, which says how strongly one place acts on another, and the share of the domain for which each point stands.

### Four ways to write the kernel

A kernel for a field on 1,000 points has a million entries. To determine them without any assumption, one needs at least 1,000 independent pairs of input and output, and many more if the data contain noise. Each architecture therefore assumes a form for the kernel, and this form is an assumption about the operator.

| Layer         | Form of the kernel                                                           | For the cooling ring                                                                               | Suited to                                           | Limit                                             |
|:--------------|:-----------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------|:----------------------------------------------------|:--------------------------------------------------|
| Fourier layer | depends only on the distance $x - y$ and contains only waves up to $k_\text{max}$ | the three factors 1, ½, 1/16                                                                       | smooth fields on even grids, effects that reach far | the same everywhere, a periodic box               |
| Graph layer   | zero beyond a radius, or beyond the neighbours                               | several exchanges one after the other                                                              | irregular points, local effects                     | needs many layers for a large distance            |
| DeepONet      | a sum of products: functions of $x$ times numbers read from $v$    | the five functions 1, $\cos\theta$, $\sin\theta$, $\cos2\theta$, $\sin2\theta$, times five numbers from the readings | outputs that are mixtures of a few shapes           | fixed places of the readings in the original form |
| Attention     | calculated from the input itself                                             | not needed here                                                                                    | dependencies that change with the input             | pairs of all points, costly for large meshes      |

For our ring, whose waves end at $k = 2$, the first and the third row give the same result, and the second one comes close to it. For a start with finer waves, five functions would be too few. The choice matters as soon as the operator is less simple. If the steel of the ring had a different conductivity on one side, the Fourier layer alone could not describe it, because then the weight depends on more than the distance (see the box in Section 4). A network for such a ring therefore alternates these layers with nonlinear steps and receives the conductivity as a second input.

In DeepONet, the functions of $x$ come from a part of the network called the trunk, and the numbers from another part, the branch. The output is always a mixture of the same few shapes. An edge that stands at a different place for each input is a bad case: to reproduce sharp edges at ten different places exactly takes at least ten shapes. A linear operator of this sort is called low-rank, and the number of shapes is its rank. The branch may depend on the input in a nonlinear way, but the shapes stay fixed.

Attention [Azizzadenesheli et al. 2023, Section 2.2 Formulation] fits into the picture as a kernel that depends on the input. In the usual form, its weights are positive and add up to 1 at each receiving point, so a single step of attention, before the values are mixed by learned matrices, is a mean in the sense of Section 7.

**To remember.** Each architecture restricts the kernel in its own way. Ask which operators are simple in this form: shifts of one pattern, effects between neighbours, mixtures of few shapes, or weights that change with the input.

### Linear sums are not enough

A chain of weighted sums with fixed weights is again a weighted sum. Without nonlinear steps between the layers, a network of such sums could describe only linear operators at any depth. (Attention is an exception, since its weights depend on the input and the layer is therefore nonlinear itself.) Conduction with constant properties is linear. The flow of blood is not, and neither is the map from the *shape* of a vessel to the flow in it, even if the flow itself is slow and obeys a linear equation: a tube of twice the width does not have twice the flow.

The nonlinear steps act at each place separately. They make the network general, and they also create the fine waves of Section 5.

The solution of an equation as a weighted sum

For a linear equation with fixed coefficients and a fixed boundary, the map from the source to the solution is a weighted sum, and its kernel has a name: the Green’s function.

The value $\kappa(x, y)$ is the solution at $x$ for a source concentrated at $y$. For the rod of **M1**, it is a tent with its top at $y$. Every source is a sum of concentrated ones, and since the equation is linear, the solutions may be added with the same weights. The influence function in M1, section 8, is the same kernel, read with $x$ fixed and $y$ running.

This explains why networks that are built from kernels are a plausible choice for equations. It does not show that the learned kernel resembles the true one. If the coefficients belong to the input, as in a flow through a material with changing permeability, the map is no longer linear in them, and no single kernel exists.

## 9. Independence of the grid

**In short.** A network for functions should give nearly the same answer on a coarse and on a fine grid. A plain sum over points does not: it grows with their number, and crowded regions count too much. A sum weighted with the share of each point converges, if the kernel and the field are smooth enough. Even then, “independent of the grid” can have four meanings, from “the program runs on any grid” to “the results on two grids are identical”. An approximation theorem concerns another question. It says that a good network exists, and not that training finds it.

### Why plain sums grow

Let a layer calculate at each point the sum of the temperatures of all points within 90°. At 0°, on the ring with 8 thermometers, five points take part, and the sum is 55 °C. With 16 thermometers it is 103, with 32 it is 198, and with 64 it is 389. The ring has not changed. A network that was trained with 8 points has learned to work with numbers around 55, and it receives seven times as much on the finer grid. If two such layers follow each other, the factor is squared.

> **Calculation.** Sum of the readings within 90° of 0°: 8 points: 5 readings, sum 55 °C, weighted 13.8 °C; 16 points: 9 readings, sum 103 °C, weighted 12.9 °C; 32 points: 17 readings, sum 198 °C, weighted 12.4 °C; 64 points: 33 readings, sum 389 °C, weighted 12.2 °C; True mean over the half ring: 10 + 6/π = 11.9 °C

Weighted with the share of each point, the same sums are 13.8, 12.9, 12.4, and 12.2, and they approach 11.9, the true mean over the half ring. (Here we divided by the length of the half ring, 180°.) This sum still contains an error on coarse grids, because the two points at the border count fully although only half of their share lies inside. The error shrinks with the spacing.

### Why dividing by the number of points is not enough

The obvious repair is to divide by the number of points. On an even grid, this works. Meshes are rarely even: they are finer where the flow changes quickly, for example near a wall or in a narrowing.

Move to twelve thermometers, one every 22.5° on the warmer half from 0° to 180°, and one every 45° on the other half. The plain mean of the twelve readings is 10.87 °C. The true mean is 10 °C. Weighted with the share of each thermometer, the result is 10.05 °C. If both halves are refined further in the same proportion, the weighted value approaches 10 °C, and the plain mean approaches 10.85 °C. It converges, and to the wrong number.

> **Calculation.** Twelve thermometers, crowded on the warm half: Plain mean: 10.87 °C; Shares: 22.5° for the crowded ones, 45° for the others, 33.75° for the two at the borders; Weighted mean: 10.05 °C; Limit of the plain mean for ever more points: two thirds of them lie on the warm half with the mean 10 + 8/π = 12.55 °C, one third on the other with 7.45 °C, together 10.85 °C

**Figure 9.** Plain sums follow the number and the crowding of the points, and weighted sums do not. On the left, the thermometers on the ring. On the right, the sum, the mean, and the weighted mean for a growing number of points. *Try:* switch between crowded and even points, and compare which curves reach the true value. *Simplified:* exact readings and a smooth temperature.

**To remember.** A sum over points approaches the integral if each one is weighted with the length, area, or volume for which it stands. Dividing by the number of points is enough only if they are spread evenly.

In a graph network, the lengths, areas, or volumes are usually not given to the sum. Some learn to compensate for the density of the mesh. Whether this works can be tested, by running the same case on meshes that are crowded at different places.

### Four meanings of one promise

Papers say that a model is “resolution-invariant”, “mesh-independent”, or “discretisation-invariant”. Four different statements hide behind these words.

| Statement                    | What it means                                                                                | What can still go wrong                                                      |
|:-----------------------------|:---------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------|
| 1\. It runs on any grid      | the program accepts any number of points                                                     | the output can be nonsense, as with the plain sum                            |
| 2\. It can be asked anywhere | the output can be evaluated at any place                                                     | the curve between the points can be invented                                 |
| 3\. It converges             | for fixed weights, the output approaches one and the same limit, however the grid is refined | the limit can be wrong, and coarse grids can differ much from it             |
| 4\. Two grids agree exactly  | every sufficiently fine grid gives the same function                                         | holds only for inputs, layers, and outputs without waves above a fixed limit |

As a layer, the plain mean of the thermometers satisfies the first two and not the third, since its limit depends on where the points are crowded.

The first three together are what Kovachki and others call discretisation invariance. They ask for a model with a fixed number of parameters that satisfies all three [Kovachki et al. 2021, Section 1.1 Our Approach, ‘Discretization-Invariant Models’], and they remark that common graph networks and transformers fail the third [Kovachki et al. 2021, Section 1.1 Our Approach, ‘Discretization-Invariant Models’]. The fourth is called representation equivalence. It is stricter, because it compares any two grids directly [Bartolucci et al. 2023, Section 3.2 Representation equivalent Neural Operators (ReNO)] and not only in the limit.

A Fourier layer shows the difference between the last two. On all even grids that can hold the waves of the input, its linear part gives the same function. The nonlinear step after it creates finer waves, which fold on a coarse grid and not, or less, on a finer one. The results then converge, and two grids in general do not agree exactly.

**To remember.** Ask which of four promises is meant: it runs, it can be asked anywhere, it converges, or it agrees exactly. None of them says that the limit is the right solution.

A square between two Fourier layers

One small example shows how a nonlinear step between two layers makes the result depend on the grid.

Take $\cos 3\theta$, square it, and let a second layer keep the waves up to 3. The true result is the constant ½. With 8 points, the folded wave returns as $½ + ½\cos 2\theta$. With 10 points, it lands at $k = 4$ and is removed, and the result is right.

> **Calculation.** A square between two layers: cos² 3θ = ½ + ½ cos 6θ, and the second layer keeps the waves up to 3; 8 points: 6 − 8 = −2, kept; 10 points: 6 − 10 = −4, removed

For this input and a square, all grids with at least 10 points agree exactly. With ReLU, whose waves have no upper limit, the folded part becomes smaller on finer grids, and in general it does not vanish on any. On even grids, such a network satisfies the third statement and not the fourth.

### Tests on several grids

None of the four statements says that the model is *accurate*. A model that returns zero for every input satisfies all of them. The error has to be measured against a reference, and on several grids. If it hardly changes from grid to grid, the grid is probably not its main cause. What remains is the error of the network itself, and this part does not become zero by refinement [Kovachki et al. 2021, Section 7 Numerical Results, ‘Remark on the Resolution’].

The choice of the grids decides what such a test can show. The plain mean of the ring is exactly 10 °C on 8 and on 16 even points, and it is 10.85 °C on 24 and on 48 points that are crowded on the warm half. Within each pair the results agree. Only the comparison between the pairs, or with the true mean, shows the fault.

> **Calculation.** The plain mean on two kinds of grids: Even, 8 and 16 points: 10.00 and 10.00 °C; Crowded on the warm half, 24 and 48 points: 10.85 and 10.85 °C; True mean: 10 °C

**To remember.** To test whether a network depends on the grid, give it the same input on several grids, both even and crowded, and compare with a reference from a clearly finer grid. Agreement between similar grids can hide an error that they share.

### What an approximation theorem promises

A well-known theorem says that a network of the DeepONet type can come as close as desired [Lu et al. 2019, Section 1 Introduction] to any continuous operator. Similar results hold for other neural operators. This property is called universal approximation. Three conditions are easily lost.

- **The inputs come from a limited set.** The theorem holds for a fixed *compact* set of input functions. Roughly, all of them have to be describable with the same finite accuracy by finitely many examples. Arbitrarily fine ripples of the same height are excluded.
- **The size of the network is not limited.** The theorem says that some number of neurons is enough. It does not say how many, and for difficult operators the number can be enormous.
- **Nothing is said about training.** The authors write that errors from training and from limited data are not considered [Lu et al. 2019, Section 1 Introduction], although these often dominate in practice. In the usual names, the theorem concerns the *approximation error*, and not the *optimisation error* or the *generalisation error*.

A theorem of this kind excludes one reason for failure: the form of the network is not the obstacle, as long as its size is not limited. For a network of a given size, it can be. Five fixed shapes cannot reproduce sharp edges at ten places exactly (Section 8). It gives no number for the accuracy of a trained model. Such numbers need a different theory [Kovachki et al. 2024, 5. Quantitative Error and Complexity Estimates], and in practice, they come from tests.

**To remember.** “Universal” means that a good enough network exists for a continuous operator and a compact set of inputs. It does not mean that training finds it, that it is small, or that it works for other inputs.

Compact sets of functions

A set of functions is compact if every sequence in it has a part that comes arbitrarily close to one of its members, and this excludes sets that contain finer and finer detail.

Take all ripples $\sin k\theta$ with the size 1. They are all bounded, and yet no part of the sequence settles down: the distance of any two, measured as the root mean square of their difference, is always 1. A network that reads the input at 13 places cannot tell most of them apart, by the folding of Section 3. No finite set of readings is enough for the whole set.

> **Calculation.** Distance of two ripples: Mean square of sin kθ − sin mθ for k ≠ m: ½ + ½ = 1, because the mean product is zero

If the slopes are bounded as well, the fine ripples have to be small, and the set becomes compact (for functions on a bounded domain, with a common bound on their values, and with the limits included). Temperatures of the ring some time after the start, with a common bound on the start, are of this kind, because conduction has removed the fine waves. Sets that are described by finitely many numbers in a closed and bounded range, such as shapes of vessels with ten parameters that act continuously, are compact too. This is the case in many training sets, and it also shows the limit: a patient outside this family is not covered by the theorem.

#### Research: conditions of the convergence and of the theorem (research level)

**Convergence of one layer.** Let $\kappa$ and $v$ be continuous on a closed bounded domain and let the weights $w_j^{(N)}$ be the sizes of cells whose diameters tend to zero. Then $\sum_j\kappa(x,y_j)v(y_j)w_j$ tends to the integral, uniformly in $x$, and uniformly over compact sets of $v$. A nonlinear step that is continuous keeps this property, and so does a finite number of layers. This is the substance of the theorem that neural operators with continuous activations are discretisation-invariant [Kovachki et al. 2021, Section 8.2 Discretization Invariance]. It contains no rate. With a kernel that is cut off at a radius, as in the example above, the integrand is not continuous. The sum still converges for continuous $v$. If $v$ and the kernel inside the radius have bounded slopes, the error is of the order of the spacing.

**Points drawn at random.** If the points are drawn with a density $\rho$, the plain mean converges to $\int\kappa\,v\,\rho\,dy$, and not to the integral. This is the number 10.85 of the crowded ring, where $\rho$ is twice as large on one half. Softmax attention divides by the sum of its own weights and has the same kind of bias.

**Growing networks.** With one weight per pair of points, each grid has another network, and the limit loses its meaning. The definition therefore fixes the number of parameters.

**Mean square error instead of worst case.** The theorem concerns the largest error over a compact set. Other versions measure the root mean square of the error over a distribution of inputs [Kovachki et al. 2024, 4.1. Encoder-Decoder-Nets, ‘Input Functions Drawn From a Probability Measure’]. They allow operators that are not continuous [Kovachki et al. 2024, 4.1. Encoder-Decoder-Nets, ‘Input Functions Drawn From a Probability Measure’], and single inputs may be badly wrong.

## 10. Symmetry

**In short.** If a ring is turned and then cools, the result is the same as if it had first cooled and then been turned. A network that describes conduction should have this property too. There are two cases. Some outputs should not change at all when the input is turned, and others should turn along. A field of arrows, such as a velocity, has to be moved *and* each arrow has to be turned. Without the second part, a quarter turn makes a source out of a circulation. A symmetry may be built into a network only if the problem has it, including the boundaries and all forces.

### Turning before or after

Turn the ring by 45°. Each reading moves on by one thermometer. In waves, the turn multiplies the coefficient $c_k$ by $e^{-\mathrm{i}k\cdot45°}$, as any delay does, and leaves all sizes as they are. Now apply the average of Section 4. It multiplies each coefficient by $G_k$. Since the order of two multiplications does not matter, it makes no difference whether the ring is first turned and then averaged, or the other way round.

This argument also works in the other direction. Suppose that a linear map on the ring treats all places alike, so that it can be exchanged with every turn from thermometer to thermometer. Then its answer to one hot point at 0° determines everything: the answer to a hot point at any other place is the same pattern, moved. Every input is a sum of hot points, so the output is a sum of moved patterns, and this is a convolution. *Linear and the same at every place* means convolution. This is the reason for the form of the layers in image networks, and for the success of waves in such problems.

A turn by 10° is another matter, because no thermometer stands at the new places. In general, it contains an interpolation, whose error belongs to the grid and not to the network.

### Two words: unchanged, and turned along

The mean temperature is the same for the turned ring. The place of the warmest point turns along with the ring. Both behaviours are correct, and they have names.

- An output is *invariant* if it does not change when the input is transformed: $F(Tf) = F(f)$.
- An output is *equivariant* if it is transformed in the corresponding way: $F(Tf) = T'F(f)$.

Here $T$ is the transformation of the input and $T'$ the one that belongs to the output. They need not be the same [Cohen and Welling 2016, Section 2 Structured & Equivariant Representations]. If the input is the shape of a vessel and the output the force on the wall, the points move and the arrows turn. Invariance is the special case in which $T'$ does nothing.

The transformations of one kind form a *group*: two of them one after the other are again one of them, each can be undone, and doing nothing is one of them. The turns of the ring by multiples of 45° are a group with eight elements, and all turns of space around one point are another one. This has a practical use. If a network is equivariant to two transformations, it is also equivariant to every combination of them, so that it is enough to build in a few that generate the group.

For a test, a few are enough only if they hold exactly, because small deviations add up. If each turn by 45° is wrong by 2%, a turn by 180° can be wrong by 8%. Passing such a test also says nothing about accuracy, since an output that is always zero passes it.

> **Calculation.** Small deviations from a symmetry add up: A map that multiplies the eight values by 1, 1.02, 1.04, 1.06, 1.08, 1.06, 1.04, 1.02; Turning before or after it, largest relative difference: 2% for 45°, 4% for 90°, 8% for 180°

Invariance has a price. A layer that is invariant too early throws away the direction, and features without a direction cannot say whether the parts of an object are placed correctly [Cohen and Welling 2016, Section 2 Structured & Equivariant Representations]. Most networks therefore use equivariant layers, and make only the last step invariant, if the answer is a single number.

**To remember.** Ask of each output whether it should stay unchanged or turn along. If the problem has the symmetry, turning first and then calculating gives the same as calculating first and then turning in the corresponding way.

### Arrows have to be turned

For temperatures, turning a field means moving the values to new places. For velocities, this is not enough. The turned field at the place $x$ is the arrow that stood at the place $R^{-1}x$ before the turn, *and this arrow is turned as well*:

$$
v'(x) = R\,v(R^{-1}x) .
$$

Here $R$ is the matrix of the turn, and $R^{-1}$ the turn back. What happens if the outer $R$ is forgotten? Take a flow that circles around the origin, $v(x) = (-x_2, x_1)$. Turn it by 90°. A circulation looks the same after a turn, and the correct formula indeed gives $(-x_2, x_1)$ again. Without the outer $R$, the result is $(x_1, x_2)$: all arrows point away from the centre. The circulation has become a source, and the flow no longer conserves mass.

> **Calculation.** A circulation turned by 90°: Turn back: R⁻¹x = (x₂, −x₁); Arrow found there: v = (x₁, x₂), which already points away from the centre; Turned arrow: R(x₁, x₂) = (−x₂, x₁), the circulation; Strength of the source in the wrong field: ∂x₁/∂x₁ + ∂x₂/∂x₂ = 2

**Figure 10.** A circulation whose arrows are not turned becomes a source. On the left, the field before the turn. On the right, the field after it. *Try:* turn by 90° with and without turning the arrows, then repeat this with the flow in a channel. *Simplified:* a flow in a plane. In space, the same holds with turns around any axis.

This error is easily made, because the three components of a velocity can be stored as three separate pictures. If the three pictures are turned like photographs in order to enlarge a training set, the network learns from flows that cannot exist. Neither the loss nor a test on data that were turned in the same wrong way shows it. A good test uses a case whose answer after the turn is known.

A stress links two directions, that of a cut and that of a force. Under a turn, both change. A strain follows the same rule.

**To remember.** For a vector field, move the arrows to their new places and turn each arrow. For a stress, turn both of its directions. The three components of a velocity are not three separate pictures.

Stress and strain under a turn

A stress or a strain at a point is a matrix $A$, and a turn acts on it from both sides.

The rule is $A' = RAR^\top$ at the moved place, where $R^\top$ is the transposed matrix. An example is a shear, $A = \begin{pmatrix}0&1\\1&0\end{pmatrix}$. Turned by 45°, it becomes $\begin{pmatrix}-1&0\\0&1\end{pmatrix}$, a compression in one direction and a stretch in the other. It is the same state in the material, seen from other axes. Quantities such as the eigenvalues are unchanged, and the stored energy of a material without preferred directions may depend only on them (**M6**).

> **Calculation.** A shear seen after a turn by 45°: R has the rows (0.707, −0.707) and (0.707, 0.707); R A Rᵀ has the rows (−1, 0) and (0, 1); The eigenvalues are −1 and 1 before and after

### When the symmetry does not hold

The equations of flow for blood, taken as a fluid without preferred directions and without outer forces, are the same for every direction. The problem that is solved need not be. Gravity has a direction. The inlet of a vessel lies at one end, and a turned vessel has a turned inlet. If the whole case is turned with everything that belongs to it, the symmetry holds. If one part is kept fixed, it does not. Images have further directions of their own: the image points of a scan are often longer in one direction, and patients usually lie in the same position.

Reflections deserve their own thought. The heart is not symmetric, and a reflected artery bends to the other side.

Before a symmetry is built in, write down what is turned: the shape, the boundary values, the forces, and the directions of the material. Each of them has to be an input of the network, or the symmetry can force a wrong answer. Suppose that an equivariant network receives only the shape of a straight tube. A half turn about an axis across its middle maps the tube onto itself and reverses every flow along it. The network can then only answer that nothing flows along the tube at its centre, whatever the training data say. It has to be told where the inlet is.

### Three ways to a symmetric network

How can a network obtain the property? Three ways are common. The lectures **pn4** (section 6) and **t10** (section 4) compare their results. Here is what each one guarantees.

| Way                           | Idea                                                                           | How far the symmetry holds                                                                                                | Price                      |
|:------------------------------|:-------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------|:---------------------------|
| Turned copies in the training | the network sees each case in many orientations                                | approximately, and only for orientations and shapes like those of the training                                            | time for training          |
| Layers with built-in symmetry | each layer satisfies the rule for every weight                                 | for the turns that were built in: exactly, apart from rounding and the grid, for all inputs, and also before the training | restricted layers          |
| A standard position           | the input is turned into a standard orientation, and the output is turned back | exactly, as long as the input has one standard position                                                                   | jumps where it has several |

**Built-in layers** calculate, for instance, only with distances between points and with directions from point to point. They restrict what may follow. A nonlinear function may be applied to the length of an arrow and not to its components one by one, because the components depend on the axes.

**A standard position** (canonicalisation) leaves the network itself free, because only its input and its output are turned [Kaba et al. 2022, Section 3.2 General Formulation]. For the ring, one can turn it until the wave $k = 1$ has its peak at 0°. Every turned version of the same ring then arrives in the same position. This fails for inputs with a symmetry of their own [Kaba et al. 2022, Section 3.2 General Formulation]. They have several standard positions, and a small disturbance decides which one is chosen. Cylinders and spheres are examples, and a straight vessel is almost one.

**To remember.** Turned copies teach a symmetry approximately, layers with built-in symmetry hold it for all weights, and a standard position holds it as long as this position is unique and does not jump.

A ring without a unique standard position

If the temperature of the ring is $10 + 2\cos 2\theta$, no exactly equivariant rule gives it a single standard position.

The rule of the text looks for the peak of the wave $k = 1$, and there is none. A small disturbance with one period decides how far the ring is turned, and the input of the network jumps.

Another rule turns the warmest point to 0°. But there are two warmest points, at 0° and at 180°, and the smallest disturbance decides between them. The input of the network is almost the same in both cases. Its output is turned back by 0° or by 180°, so now the output jumps.

The reason is that the ring looks the same after a turn by 180°. The Research part shows that no exactly equivariant rule can exist for such an input. The authors of the method therefore work with a weaker demand (Kaba et al. 2022).

Symmetric layers on a grid, and what they cost

On a square grid, exactly four turns map the grid onto itself, and the cost of a layer that respects them grows with this number.

The group called p4 contains all shifts by whole image points and the turns by 90°. With reflections it is called p4m. At one fixed point, p4 has 4 elements and p4m has 8. On a cubic grid in space, there are 24 turns, and 48 elements with reflections.

A network for p4 applies each filter in all four orientations and keeps the four results apart. The next layer then works on a stack of four fields, and a turn of the image turns each field and exchanges their order. Per filter that is learned, the first layer calculates 4 convolutions. Each further layer calculates 16, since each of four orientations at the output collects from four at the input. The number grows with the square of the number of elements. The first layer and the later ones differ in this way [Cohen and Welling 2016, Section 7.1 Filter transformation]. Usually, fewer different filters are then learned, so that the total cost stays similar.

> **Calculation.** Convolutions per learned filter: p4: 4 in the first layer, 4 × 4 = 16 in each further one; p4m: 8 and 64; Cubic grid with reflections: 48 and 48 × 48 = 2,304

Turns by other angles do not map the grid onto itself. Layers for all angles exist, and in them the filters are built from waves around the centre. On points of a mesh, no grid stands in the way, and distances and directions are enough.

#### Research: groups and proofs in short (research level)

**Combination.** Let $F$ satisfy $F(T_gf) = T'_gF(f)$ for the elements $g$ and $h$ of a group, and let $T_{gh} = T_gT_h$ and $T'_{gh} = T'_gT'_h$. Then $F(T_{gh}f) = F(T_gT_hf) = T'_gF(T_hf) = T'_gT'_hF(f)$. A stack of layers is equivariant if the action on the output of each layer is the one on the input of the next.

**Convolutions.** Let $F$ be linear on signals with $N$ places around a ring, and let it commute with the shift $S$. With the unit signal $e_0$ and $e_m = S^me_0$, one has $F(f) = \sum_mf_mF(S^me_0) = \sum_mf_mS^mF(e_0)$. This is the convolution of $f$ with $g = F(e_0)$. All such maps commute with each other and have the waves as common eigenvectors.

**Averaging over a group.** For a finite group, $\bar F(f) = \frac{1}{|G|}\sum_g(T'_g)^{-1}F(T_gf)$ is equivariant for every $F$, and this does not make it right. A map that always answers with the same arrow becomes, averaged over the four quarter turns, a map that always answers zero. Used after the training, this costs $|G|$ evaluations. If the loss is convex in the parameters and unchanged under the group, and the training set contains all turned copies, then a linear model that has a minimiser also has an equivariant one, the mean of the minimiser over the group. If the minimiser is unique, it is equivariant. For a deep network, nothing of this kind follows from copies alone.

**Standard position.** With a function $h$ that returns a group element and satisfies $h(T_gf) = g\,h(f)$, the map $T'_{h(f)}F(T_{h(f)}^{-1}f)$ is equivariant. If $f$ itself is unchanged by some $g$ other than the identity, this condition would require $h(f) = g\,h(f)$, which is impossible [Kaba et al. 2022, Appendix A Symmetric inputs and relaxed equivariance]. Near such inputs, $h$ jumps.

## 11. Magnetic resonance images

**In short.** A magnetic resonance scanner does not record the brightness of places. It records waves of the image, one after the other, and a computer calculates the image from them. Places and waves therefore exchange their roles in all rules of this lecture. The spacing of the recorded waves sets the width of the field that can be seen, and the finest wave sets the size of the image points. Skipped lines save time, and regular gaps fold the image onto itself. Several coils, or knowledge about images, are needed to unfold it.

### What the scanner records

In a strong magnetic field, the hydrogen nuclei of the body answer a radio pulse with a signal of their own. In the simplest picture, each small piece of tissue sends an arrow that turns at a rate proportional to the magnetic field at its place. If the field is the same everywhere, all arrows turn together, and the antenna receives only their sum. The places cannot be told apart.

The scanner therefore makes the field slightly stronger on one side than on the other, for a short time. Arrows on this side run ahead, and those on the other side fall behind. After this, the angle of each arrow is proportional to its place $x$. The antenna again receives the sum of all arrows, and this sum is now

$$
s(k_x) = \int m(x)\,e^{-2\pi\mathrm{i}k_xx}\,dx .
$$

Here $m(x)$ is the brightness of the tissue, and $k_x$ counts how many full turns the angle makes per metre. This is the formula of Section 2. The sum of the turned arrows is the matching with one wave, and physics carries it out instead of a computer. The received signal is the Fourier transform of the object [Çukur et al. 2025, II-B Spatial Encoding in k-Space]. The set of the recorded values is called k-space. A stronger or longer change of the field gives a larger $k_x$, so the scanner can choose which waves it measures.

**Running example.** Take the eight temperatures as the brightness of eight image points in a row. A scanner would not deliver 15, 14.95, 12, and so on. It would deliver the coefficients: 10 for $k = 0$, $1.5 - 2\mathrm{i}$ for $k = 1$, 1 for $k = 2$, and the partners for the negative wavenumbers. The image is then the sum of these waves.

### Spacing and range of the waves

The scanner records a finite number $N$ of wavenumbers along each direction, with the spacing $\Delta k$. Two rules follow, and both are those of Section 3 with exchanged roles.

**The spacing sets the field of view.** Two places whose distance is $1/\Delta k$ get the same angle at every recorded wave, apart from full turns. They cannot be told apart. The image repeats with this period:

$$
\text{FOV} = \frac{1}{\Delta k} .
$$

Tissue outside the field of view does not vanish. Unless its signal is filtered out before the sampling, it is folded into the image on the other side. In a field of 20 cm, centred at zero, an arm at 15 cm appears at −5 cm.

**The range sets the size of the image points.** $N$ waves give $N$ independent numbers over the field of view, so the points have the size

$$
\Delta x = \frac{\text{FOV}}{N} = \frac{1}{N\,\Delta k} .
$$

For a field of 20 cm and 64 waves, the spacing is 5 per metre, the finest wave has 160 periods per metre, and the points are 3.1 mm wide. To halve the size of the points, the range has to be doubled, with twice as many waves. A program may also show the image on more points, by adding zeros beyond the recorded range. This gives a smoother picture without new information. The true resolution can be lower than the size of the points suggests [Dyverfeldt et al. 2015, Spatial and temporal resolution].

> **Calculation.** Spacing and range for a field of 20 cm: Spacing: 1 ÷ 0.2 m = 5 per metre; Finest wave: 32 × 5 = 160 per metre; Image points: 0.2 m ÷ 64 = 3.125 mm; An arm at 15 cm: 15 − 20 = −5 cm

Since the range ends abruptly, a bright edge is accompanied by the ripples of Section 5. One small bright point appears as a main spot with a width of about 1.2 image points at half of its height, and with small ripples beside it. This picture of a single point is the point-spread function of the scan.

> **Calculation.** Width of the main spot in an ideal scan: Height at the distance of x image points: sin(πx) ÷ (πx); Half of the height at x = 0.603; Width: 2 × 0.603 = 1.21 image points

**To remember.** In a scan, the spacing of the recorded waves sets the field of view, and their range sets the size of the image points. Tissue outside the field is folded into it, unless its signal is filtered out before the sampling.

### Skipped lines

An image in a plane needs waves in two directions. In the usual method, one line of k-space, with all its points, is recorded quickly after each pulse. The field stays changed while the antenna receives, so that the angle per metre grows steadily, and the recording moves through k-space [Zbontar et al. 2018, Section 2 Introduction to MR Image Acquisition and Reconstruction] along this line. In the other direction, the field is changed once before the recording, which sets one wavenumber for the whole line. The next line needs the next pulse. (Along a line, the receiver can usually filter out signals from outside the field of view. From one line to the next, it cannot.) The time of the scan is therefore proportional to the number of lines. Recording fewer of them is the main way to a faster scan, and the ratio of all lines to the recorded ones is the acceleration factor $R$.

There are two ways to record fewer lines [Zbontar et al. 2018, Section 2 Introduction to MR Image Acquisition and Reconstruction]: stop earlier, which blurs, or leave gaps, which folds. The running example shows both, and a third choice is a variant of the second.

- **Only the slowest waves.** Keep $k = -1, 0, 1$. The result is $10 + 5\cos(\theta - 53.1°)$. The wave with two periods is gone, and the rest is correct.
- **Every second wave.** Keep only the even wavenumbers, and set the others to zero. The image becomes 12, 10, 8, 10, 12, 10, 8, 10. Each value is the mean of the true value and the one four places away: $(15 + 9)/2 = 12$. [Calculation: Only the even waves of the ring: Without k = ±1, 10 + 2 cos 2θ is left: 12, 10, 8, 10, 12, 10, 8, 10; The same from the readings: (15 + 9) ÷ 2, (14.95 + 5.05) ÷ 2, (12 + 4) ÷ 2, (10.71 + 9.29) ÷ 2] The strongest wave has vanished, and a pattern with two equal halves remains. The image looks clean and is wrong.
- **Random lines.** If the gaps are irregular, the copies are irregular too. Each point is spread along the direction of the gaps, and the sum looks like noise. Such an error is easier to separate from an image than a second copy of the image.

**Figure 11.** The choice of the recorded lines decides between copies, blur, and noise. On the left, the recorded lines of k-space (vertical direction). On the right, the image that follows if the missing lines are set to zero. *Try:* compare the three choices with half of the lines, which need the same time, with the complete recording. *Simplified:* a drawn object of 64 by 64 points, one coil, no noise, and nothing moves. The random choice always contains the eight slowest waves.

**To remember.** With missing lines set to zero, regular gaps give copies, a cut at high wavenumbers gives blur, and random gaps give an error that resembles noise. In all cases, something else has to supply what was not recorded: further coils, or knowledge about images.

### What replaces the missing lines

**Several coils.** Modern scanners receive the signal with many small antennas, called coils, placed around the body. Each coil sees the tissue nearby more strongly [Zbontar et al. 2018, Section 2.1 Parallel MR Imaging]. Take every second line again, so that the values 15 and 9 are laid on top of each other. One coil sees the first place with the full strength and the second one with half. It measures $15 + 4.5 = 19.5$. For another coil it is the reverse, and it measures $7.5 + 9 = 16.5$. If the strengths are known, these are two equations with two unknowns, and they have one solution: 15 and 9. The image is unfolded.

> **Calculation.** Two coils, two places on top of each other: 15 + 0.5 × 9 = 19.5, and 0.5 × 15 + 9 = 16.5; First place: (19.5 − 0.5 × 16.5) ÷ (1 − 0.25) = 15; Second place: (16.5 − 0.5 × 19.5) ÷ 0.75 = 9; Independent errors of 0.1, sensitivity 0.5: 0.1 × √(1 + 0.25) ÷ 0.75 = 0.15; Sensitivity 0.9: 0.1 × √(1 + 0.81) ÷ 0.19 = 0.71

The coils have to see differently. If the second sensitivity is 0.9 instead of 0.5, the two equations are almost the same. An error of 0.1 in the measurements then causes an error of about 0.7 in the result, and it was 0.15 before. This limits how many lines can be skipped. The method, which needs the sensitivities of the coils [Zbontar et al. 2018, Section 6.2 Multi-coil Classical Baselines] from a separate or the same recording, is called parallel imaging.

**Knowledge about images.** Images are not arbitrary. Large parts are smooth, and edges are few. The method called compressed sensing looks for the image that fits the recorded data and can be described with few large numbers. It benefits from random gaps [Çukur et al. 2025, III Classical Reconstruction Methods], whose errors are not simple in this sense. A trained network replaces this rule by what it has learned from many images. What a network adds in the gaps is an assumption and not a measurement, and **hc8** (section 2) shows how this can hide or invent a small finding.

### Keeping the data

Whatever a network proposes, some waves were measured, and the result should respect them. A step of data consistency takes the image of the network, calculates its waves, and compares them with the recording. At wavenumbers that were not recorded, it keeps the value of the network, $\hat y$. At recorded ones, it mixes the recorded value $y$ with the one of the network:

$$
y_\text{new} = \frac{\lambda_\mathrm{dc}\,y + \hat y}{1 + \lambda_\mathrm{dc}} .
$$

The number $\lambda_\mathrm{dc}$ says how much the recording is trusted. For $\lambda_\mathrm{dc} = 3$, a recorded value of 10 and a proposal of 10.4 give 10.1. For a very large $\lambda_\mathrm{dc}$, the recording replaces the proposal. With several coils, the step is no longer a formula for each wave, and a system of equations has to be solved.

> **Calculation.** A step of data consistency: (3 × 10 + 10.4) ÷ (1 + 3) = 10.1

Many networks alternate such steps with learned ones. If such a step comes last, the result agrees with the measured waves, up to the weight and the noise. With a large weight, this is true for any proposal, even for an empty image, so the agreement is no sign of a good network. With one coil, nothing is guaranteed for the gaps. An image can agree with every recorded value and still contain a structure that does not exist, if the waves of this structure lie in the gaps. With several coils, each recorded value also contains parts of waves in the gaps [Zbontar et al. 2018, Section 6.2 Multi-coil Classical Baselines], so that the recording restricts these as well. If the strengths of two coils are known and differ at every pair of places as in the example above, it even determines them completely, apart from the noise.

**To remember.** Data consistency protects what was measured, with its noise and its errors. What the recording leaves open comes from the assumptions or from the training, and agreement with the recorded data does not test it.

Tests with scans that were thinned out afterwards

Many studies do not skip lines in the scanner. They take a complete recording and delete lines afterwards, and this can make a method look better than it is.

One source of error is the origin of the “complete” recording. Images in public collections are often finished images, and k-space is calculated back from them. The finished image may have been enlarged by adding zeros around the recorded waves. If lines are then deleted at random with a dense centre, the true data are sampled more densely than the stated factor [Shimron et al. 2022, Data Crime I: Zero-Padded k-Space Data], and the results are too good. Images without phase are another simplification, because half of their waves follow from the other half.

A related fault appears in tests with simulations. If the same discrete model is used to produce the data and to reconstruct the image, its errors cancel. This is known as an inverse crime [Shimron et al. 2022, ¶4].

When reading such a study, look for three facts: whether raw data of several coils were used, whether the lines were skipped during the scan or afterwards, and whether noise and motion were present.

#### Research: scans as linear operators (research level)

Let $m$ be the vector of the image, $S_c$ the diagonal matrix with the sensitivities of the coil $c$, $F$ the Fourier transform scaled to preserve lengths, and $M$ the matrix that selects the recorded lines. The data are $y_c = MFS_cm + n_c$, with independent complex Gaussian noise of equal size in all coils (after a linear transformation of the coils, if necessary). Stacked over the coils, $y = Am + n$.

**Folding.** For one coil with $S = 1$ and every $R$-th line, $F^{-1}M^\top MFm$ is the mean of $R$ shifted copies, with the distance $\text{FOV}/R$.

**Unfolding.** For a regular pattern, the problem separates into small systems. Each one has $R$ unknowns, the values at the places that fold together, and as many equations as there are coils. It has a unique solution if the matrix of sensitivities at these places has the rank $R$, for which at least $R$ coils are necessary. The noise of the result grows with the inverse of $S^*S$ (the superscript \* means transposed and complex conjugate), and differs from place to place.

**Consistency.** Minimising $\lambda_\mathrm{dc}\lVert Am - y\rVert^2 + \lVert m - \hat m\rVert^2$ gives $(\lambda_\mathrm{dc} A^*A + I)\,m = \lambda_\mathrm{dc} A^*y + \hat m$. For one coil with $S = 1$, $A^*A$ is diagonal in waves, and the formula of the text follows. Other texts put the weight on the network instead [Aggarwal et al. 2017, III-A Unrolling the recursive network], so that a large number means the opposite. For several coils, the system is solved iteratively, for example with conjugate gradients inside the network [Aggarwal et al. 2017, III-B Data consistency layer].

## 12. Velocity, noise, and coarse image points

**In short.** A scanner can also measure velocity, because blood that moves through a changing magnetic field gets an additional angle. An angle is known only up to full turns, so velocities beyond a limit are read wrongly, often with the opposite sign. A high limit avoids this and raises the noise. In addition, each image point shows the mean velocity over its volume. For the parabolic profile between two walls, the simplest estimate of the slope at the wall then loses much more than the peak in the middle.

### Velocity as an angle

The image that is calculated from the recorded waves consists of complex numbers. The length of each number is the brightness of the image point, and Section 11 used nothing else. Its angle can carry a velocity [Ferdian et al. 2020 (4DFlowNet, Front. Phys.), Generating Training Data, ‘Bridging the “CFD-4D Flow” Gap—Downsampling in the Frequenc…’].

In Section 11, a changing field gave each place its own angle. A second change of the field, equally strong and opposite, undoes this for everything that stands still. Blood that has moved between the two changes sees another field the second time, and an angle remains that is proportional to its velocity. Images are recorded with two different settings and subtracted, in order to remove all other causes of an angle. This is phase-contrast imaging. Recorded for three directions of the velocity, over a volume, and over the heartbeat, it is called 4D flow MRI.

The strength of the setting is described by the velocity that gives half a turn, 180°. It is called $v_\text{enc}$, from velocity encoding. The velocity follows from the angle $\varphi$ as $v = v_\text{enc}\,\varphi/180°$. An angle beyond half a turn cannot be told from a turn in the other direction [Dyverfeldt et al. 2015, Scan parameters]. The velocity that is read is

$$
v_\text{read} = v - 2v_\text{enc}\cdot\operatorname{round}\!\left(\frac{v}{2v_\text{enc}}\right) .
$$

This is the formula of Section 3, with the velocity in place of the wavenumber and $2v_\text{enc}$ in place of the number of points. With $v_\text{enc} = 1$ m/s, a velocity of 0.8 m/s is read correctly. 1.3 m/s is read as −0.7 m/s, and −1.6 m/s as 0.4 m/s. The fastest blood in a narrowing then seems to flow backwards. This is called phase wrapping.

> **Calculation.** Velocities read with a limit of 1 m/s: 0.8: 0.8 ÷ 2 rounds to 0, so 0.8 m/s; 1.3: 1.3 ÷ 2 rounds to 1, so 1.3 − 2 = −0.7 m/s; −1.6: −1.6 ÷ 2 rounds to −1, so −1.6 + 2 = 0.4 m/s

**Figure 12.** Velocities beyond the limit of the scan are read wrongly, often with the opposite sign. The dashed curve is the true profile across a vessel with a peak of 1.3 m/s, the solid one is the reading, and the dotted lines are the limits. The band shows the noise. *Try:* lower the limit from 2 m/s until the middle jumps, and watch the width of the band. *Simplified:* one direction of flow, a parabola, the same signal strength everywhere, and no averaging within an image point.

Correcting wrapped velocities

Wrapped values can often be corrected, because true velocities are more regular than wrapped ones.

True velocities change gradually from point to point and from one time to the next. A common way therefore looks for abrupt changes, for instance in time [Dyverfeldt et al. 2015, Phase wraps, velocity aliasing]. A jump of more than $v_\text{enc}$ between neighbours is suspicious. Adding or subtracting $2v_\text{enc}$ makes it smaller. This is right as long as the true values of two neighbours differ by less than $v_\text{enc}$. Where the flow itself changes abruptly or the image is coarse, it can fail without a warning. With $v_\text{enc} = 1$ m/s, a flat profile of 1.3 m/s next to tissue at rest is read as −0.7 m/s everywhere. No jump in this image exceeds the limit, and the wrong field looks regular. Earlier times of the same beat, when the blood was slower, can show the fault, if the velocity changes by less than $v_\text{enc}$ from one time to the next. A network that is trained with the recorded angles can avoid the jump by comparing $e^{\mathrm{i}\varphi}$ instead of $\varphi$, so that both readings of the same arrow count as equal. This removes the error at the jump and does not decide which velocity is the true one.

> **Calculation.** A wrapped profile without a suspicious jump: Limit 1 m/s, true values 0, 1.3, 1.3, 1.3, 0 m/s; Read: 0, −0.7, −0.7, −0.7, 0 m/s; Largest jump: 0.7 m/s, below 1 m/s, so nothing is corrected

### Noise

The noise of the received signal adds a small random arrow to the true one. The angle of the sum changes by roughly the sideways part of the random arrow, divided by the length of the true one. For a signal of the size $A$ and noise of the standard deviation $\sigma$ in each of its two coordinates, with $\sigma$ much smaller than $A$, and for the difference of two recordings, this gives

$$
\sigma_v \approx \frac{\sqrt2}{\pi}\cdot\frac{\sigma}{A}\cdot v_\text{enc} .
$$

For $A/\sigma = 10$ and $v_\text{enc} = 1$ m/s, the velocity has a standard deviation of 4.5 cm/s. If the signal is equally strong, it is the same for fast and slow blood. In the middle of an artery, with 1 m/s, this is small. Near the wall or in the recirculating flow of an aneurysm, with 5 cm/s for example, it is almost as large as the velocity itself.

> **Calculation.** Noise of a velocity: Angle of one recording: σ ÷ A = 0.1 radians; Difference of two: √2 × 0.1 = 0.141 radians; Velocity: 0.141 ÷ π × 1 m/s = 4.5 cm/s

The formula also shows the conflict. A high limit avoids wrapping, and the noise grows in proportion to it [Dyverfeldt et al. 2015, Noise propagation and confidence]. The usual advice is a limit slightly above the largest expected velocity [Dyverfeldt et al. 2015, Scan parameters]. For flow through narrowings and leaking valves, scans with more than one limit can help [Dyverfeldt et al. 2015, Scan parameters]: the high limit finds the right turn, and the low one gives the accuracy.

**To remember.** The noise of a measured velocity is, for a given strength of the signal, proportional to the chosen limit $v_\text{enc}$, and not to the velocity. Slow flow therefore has the largest relative error, and a limit below the peak velocity can reverse the fastest flow.

Noise in decibels

The ratio of signal to noise is often given in decibels, and the number depends on whether powers or sizes are compared.

The signal-to-noise ratio in decibels (dB) is ten times the decimal logarithm of a ratio of *powers*. A power is the square of a size, so for sizes the factor is twenty. A ratio of 20 dB means 100 times the power and 10 times the size. Doubling the size adds 6 dB. In the training of 4DFlowNet, a network for flow images, noise was added so that the signal-to-noise ratio was between 14 and 17 dB [Ferdian et al. 2020 (4DFlowNet, Front. Phys.), Generating Training Data, ‘Data Augmentation and Patch Generation’]. The signal then has 5 to 7 times the size of the noise. Before two numbers are compared, one has to know how the noise was defined: for each coordinate or for both together, inside the vessel or over the whole image. A better ratio also does not make every quantity better. It does not remove the wrapping, and larger image points improve it while they make the estimated slope at the wall worse.

> **Calculation.** Decibels and sizes: 14 dB: 10^(14 ÷ 20) = 5.0; 17 dB: 10^(17 ÷ 20) = 7.1; Twice the size: 20 × log₁₀ 2 = 6.0 dB

The noise of the *brightness* follows another rule. The length of an arrow is never negative. Take an image from a single coil. Where there is no signal, the brightness has a Rayleigh distribution, and every angle is equally likely [Ferdian et al. 2020 (4DFlowNet, Front. Phys.), Generating Training Data, ‘Bridging the “CFD-4D Flow” Gap—Downsampling in the Frequenc…’]. The brightness there has the mean $1.25\,\sigma$ and the standard deviation $0.66\,\sigma$. The spread of the brightness in the dark background of such an image therefore gives a noise that is too small by a third.

> **Calculation.** Brightness where there is no signal: Length of an arrow with two independent coordinates, each with the standard deviation σ; Mean: √(π/2) σ = 1.25 σ; Standard deviation: √(2 − π/2) σ = 0.66 σ

### Coarse image points

Each image point shows a mean over its volume, weighted by the point-spread function of Section 11. What does this do to the quantities that matter for blood vessels?

Take the simplest profile, a parabola between two parallel walls, zero at the walls and 1 in the middle. Divide the width into $n$ equal image points that fit exactly between the walls, and let each of them show the plain mean. The highest value is then a little too low. The slope at the wall is often estimated from the point next to the wall: its value, divided by the distance of its centre from the wall. Our calculation gives for even $n$:

| Points across the width | Peak, share of the true one | Slope at the wall, share of the true one |
|------------------------:|----------------------------:|-----------------------------------------:|
|                       2 |                         67% |                                      67% |
|                       4 |                         92% |                                      83% |
|                       6 |                         96% |                                      89% |
|                      10 |                         99% |                                      93% |

The missing share is $4/(3n^2)$ for the peak and $2/(3n)$ for the slope. Twice as many points divide the error of the peak by four and that of the slope only by two. Since the wall shear stress is the viscosity times this slope, it suffers more than the peak.

> **Calculation.** Means of a parabola over n equal points: Profile 4s(1 − s), slope 4 at the wall; First point: mean 2/n − 4/(3n²), divided by 1/(2n) gives 4 × (1 − 2/(3n)); Middle points for even n: 1 − 4/(3n²); For odd n one point lies in the middle, and its mean is 1 − 1/(3n²); n = 4: slope 83%, peak 92%

The averaging itself causes only a quarter of the missing slope. The other three quarters come from the estimate: even with the exact velocity at the centre of the first point, its value divided by the distance is the mean slope of this stretch, and the slope of a parabola is largest at the wall.

> **Calculation.** Two causes of the missing slope: Exact velocity at the centre of the first point, divided by the distance: 4 × (1 − 1/(2n)); With the mean over the point: 4 × (1 − 2/(3n)); Share of the estimate: (1/2) ÷ (2/3) = 75%; n = 4: 87.5% and 83.3% of the true slope

**Figure 13.** Coarse image points lower the estimated slope at the wall more than the peak. On the left, the true profile, the mean values of the image points, and the slope that is estimated at the wall. On the right, the two shares for 2 to 12 points. *Try:* find the number of points for which both errors are below 10%, and then shift the grid against the wall. *Simplified:* a parabola between two flat walls, a plain mean, and a slope that is taken from the first point that lies fully inside the vessel.

**To remember.** In our parabola, coarse image points leave the total flow unchanged, lower the peak a little, and lower the simplest estimate of the slope at the wall considerably. Most of this loss comes from the estimate and not from the averaging.

### The slope at the wall in practice

The numbers of the table belong to this profile and this way of estimating. In practice, two more things decide how good a slope is.

**The estimate.** Without noise, a curve through several points usually does better. For four points across our parabola, take the parabola that is zero at the wall and passes through the first two mean values, placed at the centres of their points. Its slope at the wall is 94% of the true one instead of 83%. With noise it pays for this: its random error is 1.5 times that of the simple estimate, because the noise of the first point now counts one and a half times.

> **Calculation.** A parabola through the wall and two points: n = 4: means 0.4167 and 0.9167 at the distances 0.125 and 0.375; Value ÷ distance: 3.333 and 2.444; Continued in a straight line to the distance 0: 3.333 + 0.444 = 3.778; 3.778 ÷ 4 = 94%

> **Calculation.** The noise of the parabola: Slope = 1.5 × first quotient − 0.5 × second quotient; The second distance is three times as long, so the noise of its quotient is a third; √(1.5² + (0.5 ÷ 3)²) = 1.51

**The noise.** A smaller image point contains less blood and gives a weaker signal. Take a signal that is 20 times as large as the noise with 4 points across. With 8 instead of 4 points, halved in all three directions, the missing share of the slope falls from 17% to 8%, and the random error of the simple estimate rises from 6.5% to 47%, although the scan takes four times as long. More image points are an advantage only as long as the signal is strong enough.

> **Calculation.** Smaller points against noise: Assumed: signal proportional to the volume of the point, peak 1 m/s, limit 1.2 m/s, signal 20 times the noise with 4 points; Halved in three directions: signal ÷ 8, four times as many lines improve the ratio by 2, so 20 ÷ 4 = 5; Noise of the velocity: 2.7 and 10.8 cm/s; First point: 41.7 and 22.9 cm/s; Random error of the slope: 6.5% and 47%

A consensus of experts recommends at least 5 to 6 image points across the vessel for the volume of the flow [Dyverfeldt et al. 2015, Scan parameters], and adds that this may not be enough for the wall shear stress [Dyverfeldt et al. 2015, Spatial and temporal resolution]. Our table shows one reason. In a volume of flow, the means of all points are added, and if the points cover the whole vessel, the averaging cancels. In a slope at the wall, neither the averaging nor the distance of the first point from the wall cancels.

**To remember.** Before trusting a wall shear stress from a scan, ask how many image points lie across the vessel, how the slope was estimated, and how large the noise is near the wall.

Round vessels, shifted grids, and pulsating flow

Three more properties of a real vessel change the error of the slope at the wall, and the table above contains none of them.

In a round vessel, image points at the edge contain wall and blood. If such points are left out, the position of the grid matters. With four points across, a shift of the grid by half a point lowers the simple estimate for the same vessel from 83% to 73%. In a pulsating flow, the layer at the wall can be thinner than the parabola suggests, and the loss is then larger.

> **Calculation.** Grid shifted by half a point, four points across: First point fully inside: from 0.125 to 0.375 of the width, centre at 0.25; Its mean: 0.729; Slope: 0.729 ÷ 0.25 = 2.92, and the true one is 4, so 73%

### The whole chain

A velocity image of blood has passed through most steps of this lecture. It can contain folded tissue, blur, ripples, and lines that were filled with assumptions. Its velocities can be wrapped, and they are noisy means over image points. Before a simulation is compared with such an image, it should therefore pass through the same steps: the simulated velocity field is averaged, sampled, and given noise in the same way.

Agreement then shows that the simulation fits what the scan can see, and not that its finer details are right. With four points across the vessel, a ripple of 5% of the peak velocity that cancels within each point changes the slope at the wall by 31%, and all four values stay as they are. The training data of 4DFlowNet, a network that sharpens flow images, were made in this way: simulated velocities were turned into angles, the outer waves were cut off, noise was added, and the image was calculated back [Ferdian et al. 2020 (4DFlowNet, Front. Phys.), Generating Training Data, ‘Bridging the “CFD-4D Flow” Gap—Downsampling in the Frequenc…’].

> **Calculation.** Two flows with the same image: Parabola 4s(1 − s), and the same plus 0.05 sin(8πs); Means over four points: 0.417, 0.917, 0.917, 0.417 for both; Slope at the wall: 4 and 4 + 0.05 × 8π = 5.26, which is 31% more

## Summary

One signal, eight temperatures on a steel ring, has been split into waves, averaged, cooled, turned, and recorded.

**Two descriptions.** Evenly spaced samples of one period can be written as values at places or as sizes and delays of waves, without any loss. One complex number holds size and delay. Steps that are linear and the same at every place are weighted sums over neighbours in the first description and multiplications in the second.

**Limits.** A coarse spacing folds, and a short range blurs. Samples that are too far apart let fine waves appear as coarse ones. Products, activations, kinks, and edges create fine waves. A limited number of waves leaves ripples at edges, with an overshoot of almost 9% of the jump.

**Time and space.** For a pattern that travels unchanged, the frequency is the speed times the periods per metre. In conduction, waves fade in place, the fine ones first.

**Networks of points.** They have waves of their own. Equal and opposite exchange conserves the total, weighted with the sizes of the cells. Shares that are not negative and add up to 1 create no new extremes.

**Operators.** Layers of neural operators are weighted sums over places with different assumptions about the weights. On uneven points, a sum weighted with the share of each point converges to the integral, and a plain mean in general to another value. “Independent of the grid” has four meanings, and none of them means “accurate”.

**Symmetry.** Turning first or calculating first must give corresponding results, if the whole problem is turned. Arrows move and turn.

**Images.** A scanner records waves. Spacing sets the field of view, range sets the resolution, and regular gaps fold. Measured velocities can be wrapped, their noise grows with the limit $v_\text{enc}$, and for a parabolic profile, coarse image points lower the simplest estimate of the slope at the wall more than the peak.

**To remember.** If you remember one line from this lecture, let it be this: a coarse spacing folds, and a short range blurs, in places as well as in waves. Ask of every grid, layer, and scan which spacing and which range it has.

## Open questions

- **How should a learned operator deal with the fine waves that its activations create?** Filtering after each step removes them and also removes detail. Many networks accept the folding, and its share in their errors is not known in general.
- **What replaces waves on complicated shapes?** The waves of a network of points depend on the mesh, and those of two arteries do not correspond to each other. Maps to a standard shape, graph layers, and attention are all in use, and no clear winner is known to us.
- **When is built-in symmetry worth its restrictions?** It helps if vessels occur in many orientations. If all cases share one orientation, its advantage can vanish (**t10**, section 4).
- **How can one tell what a reconstruction has added?** Agreement with the recorded waves does not test what the recording leaves open. Methods that report an uncertainty for each image point exist, and it is hard to check them without a complete recording.

## Check yourself

1.  Write $5\cos\theta - 5\sin\theta$ as a single wave. What are its size, its delay, and the complex number $C$?
2.  The pressure in an artery with 1.2 beats per second is sampled 10 times per second. At which frequency does the tenth harmonic appear? How many samples per second are needed to read all ten harmonics?
3.  Replace each of the eight readings by the plain mean of itself and its two neighbours, with the weight ⅓ each. By which factors are the waves $k = 0$ to 4 multiplied? What is unusual compared with the weights ¼, ½, ¼?
4.  The values of $\cos4\theta$ on 12 points are squared point by point. Which waves does one read? How many points are needed to read the result correctly?
5.  Three points stand in a line, and the middle one is connected to both others with strength 1. It has 6 °C, the others 0 °C. What are the temperatures after one exchange with $\alpha = 0.5$, and with $\alpha = 0.6$? Is the sum conserved?
6.  A layer on a surface adds up the values of all mesh points within 1 cm. The mesh is refined from a spacing of 1 mm to 0.5 mm. By which factor does the output change? How can this be avoided if the mesh is uneven?
7.  The flow in a channel is $v(x) = (1 - x_2^2,\ 0)$. Give the field after a turn by 90° to the left. What results if the arrows are not turned? Does the wrong field conserve mass?
8.  A scan has a field of view of 30 cm and 150 lines. What are the spacing of the lines in k-space and the size of the image points? What happens if only every third line is recorded and the others are set to zero?
9.  With $v_\text{enc} = 0.8$ m/s, blood flows at 1.1 m/s. Which velocity is read? How large is the noise of the velocity if the signal is 15 times as large as its noise?
10. An artery is 6 mm wide, and the image points are 1.5 mm wide. Use the flat channel of Section 12. Which share of the true slope at the wall does the simple estimate give? Without noise, how small do the points have to be for an error of at most 5% with the same estimate?
11. A paper reports that its network has an error of 8% on three grids and calls it “independent of the grid, and therefore accurate”. What has been shown, and what has not?
12. A network predicts the velocity in a vessel correctly. In a test, the vessel is turned by 90°, and the three components of the reference velocity are turned like three photographs. The network agrees with this reference. Is it equivariant?
13. Two places fold onto each other. The first coil sees them with the strengths 1 and 0.2, the second one with 0.2 and 1. They measure 11 and 7. What are the two values? What happens if all four strengths are equal?

Answers

The answers follow in the order of the questions.

1.  The size is $\sqrt{25 + 25} = 7.07$. The peak lies at −45°, that is, at 315°. $C = 5 + 5\mathrm{i}$. [Calculation: Exercise 1: Size: √(5² + 5²) = 7.07; Delay: the angle of the point (5, −5), −45°; C = a − ib with a = 5 and b = −5]
2.  The tenth harmonic has 12 per second. With 10 samples per second, it is read as $12 - 10 = 2$ per second. To read all ten harmonics, more than 24 samples per second are needed. [Calculation: Exercise 2: 10 × 1.2 = 12 per second; 12 − 10 × round(1.2) = 2 per second; More than 2 × 12 = 24 samples per second]
3.  The factors are $\tfrac13 + \tfrac23\cos(k\cdot45°)$: 1, 0.80, 0.33, −0.14, and −0.33. The two finest waves are not only weakened. Their sign is reversed, so their peaks become valleys. [Calculation: Exercise 3: ⅓ + ⅔ cos(k × 45°); k = 0 to 4: 1.000, 0.805, 0.333, −0.138, −0.333]
4.  The square is $\tfrac12 + \tfrac12\cos8\theta$. On 12 points, $k = 8$ is read as $-4$, so that one reads $\tfrac12 + \tfrac12\cos4\theta$. More than 16 points are needed. [Calculation: Exercise 4: cos² 4θ = ½ + ½ cos 8θ; 8 − 12 = −4; More than 2 × 8 = 16 points]
5.  With 0.5: 3, 0, and 3 °C. With 0.6: 3.6, −1.2, and 3.6 °C. The sum is 6 °C in both cases. The middle point has the degree 2, so no step up to 0.5 creates a new extreme. [Calculation: Exercise 5: α = 0.5: ends 0.5 × 6 = 3 °C, middle 6 − 2 × 3 = 0 °C; α = 0.6: ends 3.6 °C, middle 6 − 2 × 3.6 = −1.2 °C]
6.  Four times as many points lie within the same circle, so the output grows by a factor of about 4. Multiply each value by the area for which its point stands.
7.  The correct field is $(0,\ 1 - x_1^2)$, a channel that runs upwards. Without turning the arrows, one gets $(1 - x_1^2,\ 0)$. The arrows still point to the right, and their length now changes along their own direction. The flow speeds up and slows down along its own direction without any flow to the sides, so mass is not conserved.
8.  The spacing is $1/0.3 = 3.3$ per metre, and the points are 2 mm wide. With every third line, the image contains three copies, 10 cm apart. They overlap if the object is wider than 10 cm. The scan takes a third of the time. [Calculation: Exercise 8: Spacing: 1 ÷ 0.3 m = 3.3 per metre; Points: 300 mm ÷ 150 = 2 mm; Copies: 30 cm ÷ 3 = 10 cm apart]
9.  It is read as $1.1 - 1.6 = -0.5$ m/s. The noise is about 2.4 cm/s. [Calculation: Exercise 9: 1.1 − 2 × 0.8 = −0.5 m/s; √2 ÷ π ÷ 15 × 0.8 m/s = 2.4 cm/s]
10. Four points lie across the vessel, and the estimate gives 83% of the true slope. An error of at most 5% needs $2/(3n) \le 0.05$, hence 14 points of about 0.43 mm. [Calculation: Exercise 10: n = 6 ÷ 1.5 = 4: 1 − 2 ÷ 12 = 83%; n ≥ 2 ÷ (3 × 0.05) = 13.3, so 14 points; 6 mm ÷ 14 = 0.43 mm]
11. The result suggests that, for this kind of input, the grid is not the main source of the error, and this would fit the third meaning of Section 9. It is no proof, because all three grids can miss the same detail. If the ring has a ripple $0.8\cos 24\theta$, its mean is read as 10.8 instead of 10 °C on 6, 8, and 12 points alike, an error of 8% that comes from the grid alone. A clearly finer grid would show it. [Calculation: Exercise 11: Ring with the ripple 0.8 cos 24θ, whose true mean is 10 °C; 6, 8, and 12 points: 24 is a multiple of each, the ripple is 0.8 at every point, and the mean is 10.8 °C; 32 points: 10.0 °C] The report also does not show that the results on the grids agree with each other, and least of all that 8% is small enough. The same could be said of a network that always returns the same wrong field.
12. No. In this reference, the arrows stand at the new places and still have their old directions. A network that agrees with it repeats this error. An equivariant one that is correct before the turn would fail the test, although it is also correct after the turn. The reference has to be turned as in Section 10, with the arrows.
13. The values are 10 and 5. If all strengths are equal, both coils measure the same sum, and the recording cannot separate the two places. [Calculation: Exercise 13: x + 0.2 y = 11, and 0.2 x + y = 7; x = (11 − 0.2 × 7) ÷ (1 − 0.04) = 10; y = (7 − 0.2 × 11) ÷ 0.96 = 5]

## Limits of the evidence

- **The ring is constructed.** Its temperatures contain only three wavenumbers, and its readings have no noise. It shows each effect alone. In real data, folding, blur, and noise occur together.
- **Most of the lecture is standard mathematics.** The transform, the sampling theorem, the statements on exchange, and the rules for turned fields stand in textbooks, and we give our own short derivations. They have no note in the margin unless we quote a held text.
- **The description of the scanner is simplified,** and apart from the quoted sentences it is general knowledge. We left out the relaxation of the signal, errors of the magnetic field, motion, and other paths through k-space than straight lines. The links between lines and time hold for the usual method, and there are faster ones that record several lines after each pulse.
- **The table on coarse image points is our own calculation** for a parabola between flat walls, with image points that fit exactly, and with the simplest estimate of the slope. It gives the trend and not a correction for a real scan. The example with noise assumes that the signal is proportional to the volume of an image point.
- **The formula for the noise of the velocity** holds for a signal much stronger than the noise, and for two recordings with equal and independent noise.
- **Statements on networks in general** rest on single papers: the definition of discretisation invariance on Kovachki and others, the stricter one on Bartolucci and others, and the remarks on attention on one overview. Other groups use the same words in other ways.
- **What a theorem excludes is small.** The approximation theorems do not say how large a network has to be. We did not present the newer results on this question.
- **Not covered by a held source:** dispersion in arteries, the rule for correcting wrapped velocities by the size of a jump, the way in which scans with two limits are combined, the different speed of the two directions of a scan and the filter that protects one of them, the storage of velocities as three pictures, the width of 1.2 image points of the point-spread function (our calculation for an ideal scan), and the statement that some graph networks learn to compensate for the density of a mesh.

Table of evidence

Each source that carries a statement in the text is listed here with the kind of evidence behind it.

| Statement                                                                    | Source                               | Kind of evidence                                 | Extent                       |
|:-----------------------------------------------------------------------------|:-------------------------------------|:-------------------------------------------------|:-----------------------------|
| Fast transform, two points per period, folding formula                       | Trefethen, unfinished textbook       | textbook, chapter 2                              | none                         |
| Convergence in mean square, overshoot at edges                               | Osgood, lecture notes                | lecture notes                                    | none                         |
| Waves of a graph, normalised form                                            | Shuman et al. 2012                   | review                                           | none                         |
| Eigenvalue 0 and connected parts                                             | von Luxburg 2007                     | tutorial with proofs                             | none                         |
| Strengths from angles on surfaces                                            | Bronstein et al. 2021                | book, preprint                                   | none                         |
| Sign of the patterns as a difficulty for networks                            | Dwivedi et al. 2020                  | benchmark study, preprint                        | several data sets            |
| Maximum principle stricter than stability                                    | Rees, lecture notes                  | lecture notes, formulas missing in the text held | heat equation                |
| Weighted sums as common form, attention, cost on irregular points            | Azizzadenesheli et al. 2023          | overview by authors of the methods               | none                         |
| Definition of discretisation invariance, error over grids                    | Kovachki et al. 2021                 | theory and own tests                             | several equations            |
| Stricter definition, effect of activations                                   | Bartolucci et al. 2023               | theory and own tests, preprint                   | several examples             |
| Approximation theorem and its limits                                         | Lu et al. 2019, Kovachki et al. 2024 | theorem, review                                  | none                         |
| Equivariance, layers for turns by 90°                                        | Cohen and Welling 2016               | theory and own tests                             | images                       |
| Standard position and its failure                                            | Kaba et al. 2022                     | theory and own tests                             | several tasks                |
| Recording of waves, random gaps                                              | Çukur et al. 2025                    | tutorial review, preprint                        | none                         |
| Path through k-space, two ways to record less, coils                         | Zbontar et al. 2018                  | description of a data set, preprint              | knee scans                   |
| Step of data consistency                                                     | Aggarwal et al. 2017                 | method and own tests                             | brain scans                  |
| Too good results with processed data                                         | Shimron et al. 2022                  | experiments with public data                     | several methods              |
| Limit of the velocity, its noise and its correction, image points, time step | Dyverfeldt et al. 2015               | consensus statement of experts                   | none                         |
| Velocity as an angle, noise and cut waves in training data                   | Ferdian et al. 2020                  | method and own tests                             | simulated and measured flows |

## Further reading

- **Waves and sampling:** Osgood’s lecture notes explain the Fourier transform with many examples and few formalities (Osgood, EE 261 notes). Trefethen connects it with the numerical solution of equations (Trefethen, FD and spectral methods ch. 2).
- **Networks of points:** von Luxburg’s tutorial proves the facts on the graph Laplacian on a few pages (Luxburg 2007). Shuman and others transfer filters and sampling to graphs (Shuman et al. 2012).
- **Operators:** Kovachki and others define neural operators and compare their forms (Kovachki et al. 2021). A later review treats the theory and its gaps (Kovachki et al. 2024).
- **Symmetry:** Bronstein and others derive many architectures from one idea (Bronstein et al. 2021).
- **Magnetic resonance:** Çukur and others lead from the signal to learned reconstruction (Çukur et al. 2025). The consensus statement on 4D flow is the best start for measured velocities (Dyverfeldt et al. 2015).

These lectures build on the present one:

- **pn2** and **t2** treat neural operators for flow, **pn4** treats symmetry and exchange in networks, and **hc2** uses them for the electrical waves of the heart.
- **t10** works on meshes of arteries, where messages, turns, and density of points matter together.
- **hc8** treats learned images of the heart, and **fm2** (section 3) uses the recorded waves of a scan to correct the estimate of a network.
- **cm1**, **cm3**, and **cm4** use waves in time for the pressure and the flow in arteries.
- **M2** uses the waves of a grid to explain the limits of time steps, and **M9** the standing waves of a rod.

## References

- Aggarwal et al. 2017. MoDL: Model Based Deep Learning Architecture for Inverse Problems. https://arxiv.org/abs/1712.02862
- Azizzadenesheli et al. 2023. Neural Operators for Accelerating Scientific Simulations and Design. https://arxiv.org/abs/2309.15325
- Bartolucci et al. 2023. Representation Equivalent Neural Operators: a Framework for Alias-free Operator Learning. https://arxiv.org/abs/2305.19913
- Bronstein et al. 2021. Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges. https://arxiv.org/abs/2104.13478
- Cohen and Welling 2016. Group Equivariant Convolutional Networks. https://arxiv.org/abs/1602.07576
- Dwivedi et al. 2020. Benchmarking Graph Neural Networks. https://arxiv.org/abs/2003.00982
- Dyverfeldt et al. 2015. 4D flow cardiovascular magnetic resonance consensus statement. https://pmc.ncbi.nlm.nih.gov/articles/PMC4530492/
- Ferdian et al. 2020 (4DFlowNet, Front. Phys.). 4DFlowNet: Super-Resolution 4D Flow MRI Using Deep Learning and Computational Fluid Dynamics. https://www.frontiersin.org/journals/physics/articles/10.3389/fphy.2020.00138/full
- Kaba et al. 2022. Equivariance with Learned Canonicalization Functions. https://arxiv.org/abs/2211.06489
- Kovachki et al. 2021. Neural Operator: Learning Maps Between Function Spaces. https://arxiv.org/abs/2108.08481
- Kovachki et al. 2024. Operator Learning: Algorithms and Analysis. https://arxiv.org/abs/2402.15715
- Lu et al. 2019. DeepONet: Learning nonlinear operators for identifying differential equations based on the universal approximation theorem of operators. https://arxiv.org/abs/1910.03193
- Luxburg 2007. A Tutorial on Spectral Clustering. https://arxiv.org/abs/0711.0189
- Osgood, EE 261 notes. Lecture Notes for EE 261: The Fourier Transform and its Applications. https://see.stanford.edu/materials/lsoftaee261/book-fall-07.pdf
- Rees, NSDE lecture 16. NSDE 1: LECTURE 16. https://numerical.rl.ac.uk/media/people/tyrone-rees/nsde/notes/Lecture16.pdf
- Shimron et al. 2022. Implicit data crimes: Machine learning bias arising from misuse of public data. https://pmc.ncbi.nlm.nih.gov/articles/PMC9060447/
- Shuman et al. 2012. The Emerging Field of Signal Processing on Graphs: Extending High-Dimensional Data Analysis to Networks and Other Irregular Domains. https://arxiv.org/abs/1211.0053
- Trefethen, FD and spectral methods ch. 2. Chapter 2. Fourier Analysis. https://people.maths.ox.ac.uk/trefethen/2all.pdf
- Zbontar et al. 2018. fastMRI: An Open Dataset and Benchmarks for Accelerated MRI. https://arxiv.org/abs/1811.08839
- Çukur et al. 2025. A Tutorial on MRI Reconstruction: From Modern Methods to Clinical Implications. https://arxiv.org/abs/2507.16715
