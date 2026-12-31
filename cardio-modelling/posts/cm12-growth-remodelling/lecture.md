# Growth and remodelling of heart and vessels

Source: https://xserban.github.io/folia/cardio-modelling/posts/cm12-growth-remodelling/ · Version 0.16 (2026-12-30) · Text and figures CC BY-SA 4.0; code MIT

Text in square brackets, such as [Grossman et al. 1975 (abstract), ¶4], names the paper and the location (section and paragraph, or table) that the sentence before it rests on. Equations are LaTeX. Interactive figures appear as their captions. Paragraphs that begin with “Calculation” are calculations of the authors.

*This lecture is about the slow change of the walls of heart and vessels under a changed load. It explains how a model gets from a single heartbeat to months, how thick a wall becomes if it keeps its stress, how new material differs from renewed material, and why a widening can stop or run on. It then turns to aneurysms and asks which of these models has been tested, and on what. Lecture 7 §4 for the stress in the wall of a ventricle and Lecture 8 §4 for the repeated heartbeat are enough to follow this lecture. Medical words are explained where they appear. Nothing in the lecture is medical advice.*

## Introduction

In six people whose left ventricle had long worked against too high a pressure, the wall was 1.5 cm thick, compared with 0.8 cm [Grossman et al. 1975 (abstract), ¶4] in six people without heart disease. The pressure at the peak of the beat was almost twice as high, and so was the thickness. The stress in the wall was normal [Grossman et al. 1975 (abstract), ¶4]. It looks as if the muscle had built just enough wall to feel the same load as before. With six people in each group, however, a stress that was higher by a fifth could have been missed.

> **Calculation.** Two ratios from the measurements: Peak pressure: 220 ÷ 117 = 1.88; Thickness: 1.5 ÷ 0.8 = 1.88

> **Calculation.** Difference that six people in each group can miss: Peak stress 161 ± 24 and 151 ± 14, if ± is the standard deviation, which the summary does not say; √(24² ÷ 6 + 14² ÷ 6) = 11.3, and 2.23 × 11.3 = 25; Upper end of the 95% interval: (10 + 25) ÷ 151 = 23%, and more if ± is the standard error

No model of the earlier lectures can do this. In them the wall has the thickness that the image showed, on the first day and after a year. A model that is to say how a heart looks after months of high pressure needs rules for the way in which living tissue adds, removes, and replaces material. This lecture explains these rules and asks how well they have been tested.

**Running example.** The made-up adult of this series has a left ventricle with 140 mL of muscle. As a sphere, the emptied ventricle has an inner radius of 25 mm and a wall of 11.7 mm (see Lecture 7). Now the pressure rises by one sixth, as from 120 to 140 mmHg, and stays there for months. The 120 mmHg are a round value, somewhat above the highest pressure in the loops of Lectures 3 and 8. In our calculations only the ratio of the two pressures counts. The adult describes nobody in particular, since the values come from different groups of people or were chosen by us.

**Outline.** The background names the parts of a wall and the time in which they are replaced. §1 separates the beat from the slow change. §2 calculates how thick a wall becomes if it keeps its stress, and compares the result with hearts of animals and people. §3 distinguishes new mass from renewed material. §4 shows why the change can run on without an end. §5 turns to arteries and to aneurysms, and §6 collects what has been tested.

**To remember.** A model of growth starts from an assumption about what the cells try to keep constant. The result deserves no more trust than this assumption.

## Background

**In short.** Growth changes the mass of a tissue, and remodelling changes its structure. The parts of a wall are replaced at very different speeds. Collagen takes months, muscle cells of the heart take many decades, and the elastic fibres of an artery are not replaced in adults.

**Two words.** In this field, *growth* means a change of the mass of a tissue [Cyron and Humphrey 2017, Section 1 Introduction], upwards or downwards. *Remodelling* is a change of its structure [Cyron and Humphrey 2017, Section 1 Introduction] and therefore of its mechanical properties. Both usually happen together, which explains the common term *growth and remodelling*.

**What a wall is made of.** Three parts carry most of the load. Muscle cells contract. *Collagen* forms stiff fibres that resist a strong stretch. *Elastin* forms soft elastic fibres that let an artery widen and return with every beat. The wall of the heart consists mainly of muscle, and the aorta contains much elastin.

**How fast the parts are replaced.** Cells constantly remove old material and lay down new material. This is called *turnover*, or renewal in this lecture. Its speed is often given as a *half-life*, the time after which half of the old material is gone. The *mean life* is about 1.4 times longer.

| Part                            | Time for its renewal                                                                                                                                                   | Known from                                    |
|:--------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------|
| Collagen of arteries            | half-life of 60 to 70 days [Cyron and Humphrey 2017, Section 2.2 Turnover], in high blood pressure down to 17 days [Cyron and Humphrey 2017, Section 2.2 Turnover]     | a review that does not state the species      |
| Collagen of the heart           | half-life of 80 to 120 days [Niestrawska et al. 2020, Collagen]. Some reported rates of renewal are much faster (§4)                                                   | a review that does not state the species here |
| Muscle cells of the human heart | fewer than half in a lifetime [Gebauer et al. 2022, Section 1.2 Fundamentals of G&R, ‘1.2.2 Turnover’]                                                                 | measurements, quoted in a modelling paper     |
| Elastin of arteries             | half-life of 25 to 70 years [Cyron and Humphrey 2017, Section 2.2 Turnover], and no functional ones are made in adults [Cyron and Humphrey 2017, Section 2.2 Turnover] | the same review as in the first row           |

How fast the load-bearing parts are renewed. All values are known to us through other papers and not from the original measurements.

The muscle cells need a second look. The cells stay, but the proteins inside them are replaced all the time [Gebauer et al. 2022, Section 1.2 Fundamentals of G&R, ‘1.2.2 Turnover’]. A heart muscle therefore grows by making its cells thicker or longer, and hardly by making more of them. This is called hypertrophy.

**Two shapes.** A heart that grows can thicken its wall while the chamber keeps its size. This is called *concentric*. It can also become wider, which is called *eccentric*. The papers do not agree on the second word. For some the relative thickness of the wall stays the same [Gebauer et al. 2022, Section 1.1 Phenotypes of cardiac G&R in heart failure], and for others the wall becomes thinner [Lee et al. 2016, 2. Myocardial Growth and Remodeling]. This lecture therefore says whether a wall is thicker or thinner and whether a chamber is wider or narrower.

**To remember.** Before you accept a time in the result of a growth model, ask which part of the wall is renewed, and in which species its half-life was measured.

## 1. Two clocks

**In short.** A heart beats about 100,000 times a day, and its wall changes over weeks. Growth models therefore calculate one typical beat, take one number or a few for the load from it, and advance the wall by days. Which numbers these should be is not known.

At 72 beats per minute the heart of our adult beats 104,000 times a day. A simulation in three dimensions that calculated every beat of several months would never finish. It is also unnecessary, because the wall hardly changes from one beat to the next. Elastic deformation takes seconds or less, and growth takes days to months [Cyron and Humphrey 2017, Section 3 Mathematical modeling].

> **Calculation.** Beats in a day: 72 per minute × 60 × 24 = 103,680

The two are therefore calculated in turn:

1.  Calculate the heartbeat with the present wall until the beat repeats (see Lecture 8 §4).
2.  Take one number from this beat, or a few, that stand for the load on the wall.
3.  Let the wall grow for some days under this load.
4.  Update shape and stiffness, and begin again.

If one step of growth covers ten days, a year needs 37 rounds, each with only a few beats. Lecture 10 §6 shows what a beat costs.

The second step hides a decision. During one beat the stress in the wall rises and falls. A cell could react to the highest value, to the mean, to the stretch at the end of filling, or to something else. For the heart, one group of authors writes that it remains unclear which quantity is kept [Gebauer et al. 2022, Section 4.1 Prestress]. Many models choose the peak stress for a chamber under too much pressure, and the stretch for a chamber that is filled too much. This is the most common hypothesis [Niestrawska et al. 2020, Kinematic growth theory], and the same review says that the driving factors are still unknown [Niestrawska et al. 2020, Kinematic growth theory].

The load itself also changes with time. The nerves lower a pressure within seconds, and in the loop of Lecture 8 §6 the same higher resistance gives 93 mmHg with nerves and 112 mmHg without them. A growth model that receives the second value grows a different heart. How the nerves adjust over weeks is not described in the papers that we read. The models of the heart that this lecture describes avoid the question and hold the load constant.

The preferred state of a wall

Most models assume that cells keep a preferred mechanical state, the homeostatic state. If the wall feels more than this, the cells add material, and if it feels less, they remove some.

For arteries the evidence is broad but indirect. The tension carried by one elastic layer of the aorta is similar from mouse to pig [Cyron and Humphrey 2017, Section 2.1 Tensional homeostasis], within a factor of about 2.8 [Cyron and Humphrey 2017, Section 2.1 Tensional homeostasis], although the total tension differs by a factor of 26. The stress around the wall is given as about 150 to 300 kPa [Cyron and Humphrey 2017, Section 2.1 Tensional homeostasis]. The authors add that stress and stiffness rise together in such tissue, so that one cannot easily tell which of the two the cells keep [Cyron and Humphrey 2017, Section 2.1 Tensional homeostasis].

In a dish, a gel of collagen with living cells returns towards its old tension after a disturbance. A model with two time constants described this recovery with an error of 1% [Cyron et al. 2016, 3.1. Active stress recovery by remodeling in tissue equivalents]. The two constants and the share of each had been fitted to the same curve, and the tissue had no time to grow. The experiment supports the idea of a preferred tension and says nothing on the thickness of a wall.

**To remember.** A preferred state is well supported for arteries as a tendency. Which quantity is preferred remains open.

**To remember.** A growth model sees the heartbeat through one chosen number, or through a few. Two beats that share this number are the same for it. Ask which number it is, and whether the load is allowed to change while the wall grows.

## 2. A wall under more pressure

**In short.** If a thin wall is to keep its stress at a pressure that is one sixth higher, and its radius stays the same, it has to become 17% thicker. For the thick wall of our emptied ventricle the result is 14 or 21%, depending on which stress is kept. In seven groups of animals and people under high pressure, the walls were thicker in all. In four of the seven they had gained clearly less than this rule asks for, by our calculation and if the radius had not changed.

The simplest growth model needs no computer. It assumes that the wall adds muscle until its stress is back at the old value. In a thin sphere the stress is

$$
\sigma = \frac{p\,r}{2h} ,
$$

with the pressure $p$, the radius $r$, and the thickness $h$ of the wall. If $p$ rises from 120 to 140 mmHg and $r$ stays, $h$ has to rise by the same factor to keep $\sigma$. The wall becomes 17% thicker.

> **Calculation.** Thickness that keeps the stress: 140 ÷ 120 = 1.167; The radius stays, so the thickness has to rise by the same factor, by 17%

### What the calculation hides

**A wall of the heart is not thin.** In our adult the emptied ventricle has a radius of 25 mm and a wall of almost 12 mm. The stress then differs through the wall, and one has to say which stress is meant. The inner radius stays, so the new muscle lies on the outside. If the average over the wall is kept, the wall needs 14% more thickness. If every layer is to keep the same tension, as in Lecture 7 §4, it needs 21%. The same sentence, “the wall keeps its stress”, thus gives three answers between 14 and 21%.

> **Calculation.** Thickness that the thick wall needs: Emptied: inner radius 24.8 mm, outer radius 36.5 mm; Average stress: p × rᵢ² ÷ (rₒ² − rᵢ²), so (rₒ ÷ rᵢ)² − 1 rises from 1.166 to 1.360, and the wall from 11.7 to 13.3 mm (+14%); Same tension in every layer: ln(rₒ ÷ rᵢ) rises from 0.386 to 0.451, and the wall from 11.7 to 14.1 mm (+21%)

**The radius was held fixed by us.** This is the more important point. A constant radius is no result of the calculation, but an assumption put into it. If the chamber also becomes 10% wider, the thin wall needs 28% more thickness instead of 17%. A calculation with a fixed radius can never show a heart that widens, and this widening is what one would like to foresee.

> **Calculation.** The same with a wider chamber: Stress goes with pressure × radius ÷ thickness; 1.167 × 1.10 = 1.283

**Running example.** With the average stress kept and the chamber unchanged, the ventricle of our adult grows from 140 to 168 mL of muscle. The emptied chamber still holds 64 mL. The model does not say how long this takes, nor whether the heart fills and pumps as before.

> **Calculation.** Muscle of the grown ventricle: Inner radius 24.8 mm, outer radius 24.8 + 13.3 = 38.1 mm; Volume between the two spheres: 168 mL, 20% more than 140 mL

### The rule and the measurements

The rule can be compared with hearts. A review lists the pressure and the thickness of the wall without and with a lasting high pressure for six groups of animals and one group of people, taken from earlier experiments and clinical studies [Lee et al. 2016, Section 5.1.1 Testing the Model Hypothesis]. For each group we calculated how much thicker the wall should have become if the average stress were kept and the radius had not changed. This is the authors’ own simple model, applied by us to each row of their table.

| Group                     | Pressure without and with the overload, mmHg | Thicker by, measured | Thicker by, if the stress is kept (ours) | Stress with the overload, compared with the stress without (ours) |
|:--------------------------|---------------------------------------------:|---------------------:|-----------------------------------------:|------------------------------------------------------------------:|
| Rats                      |                                   115 to 197 |                  29% |                                      47% |                                                              1.21 |
| People                    |                                   117 to 220 |                  89% |                                      69% |                                                              0.87 |
| Swine                     |                                   134 to 179 |                  12% |                                      25% |                                                              1.15 |
| Lambs                     |                                    95 to 145 |                  40% |                                      37% |                                                              0.98 |
| Sheep                     |                                   110 to 142 |                  21% |                                      21% |                                                              1.00 |
| Guinea pigs, first group  |                                     71 to 88 |                   8% |                                      17% |                                                              1.12 |
| Guinea pigs, second group |                                    62 to 115 |                   8% |                                      55% |                                                              1.68 |

Thickness of the left ventricle under high pressure. The pressures and the gain in thickness come from the table of the review, known to us only through it. It does not give the number of animals in a group. The last two columns are our calculation with the thick sphere.

Two things can be read from the table. First, in every one of the seven groups the wall was thicker under the high pressure, and in none was it thinner. Second, the amount agrees well with the rule in the sheep and lambs, exceeds it in the people, and falls short in the other four groups. In the second group of guinea pigs the pressure almost doubled, and the wall gained 0.2 mm where 1.4 mm would have been needed.

Only the second reading rests on assumptions: that the radius did not change, that the average stress is the one that is kept, and that the growth had finished. If the chamber of the rats, the swine, and the first guinea pigs had become 8 to 12% narrower, their average stress would have returned to its old value. If every layer were to keep the same tension, all seven groups would have gained too little (both by our calculation). The authors of the review call the data in general compatible with their model [Lee et al. 2016, Section 5.1.1 Testing the Model Hypothesis].

The people in the table are those of the introduction, and they are no second confirmation. They were not followed over time: patients were compared with people without heart disease.

What the table leaves open

**Radius and time.** The review gives no radius under the overload, and it does not say at which moment of the beat the walls were measured. Its authors say that the disagreement is larger in some cases [Lee et al. 2016, Section 5.1.1 Testing the Model Hypothesis] if each group is compared with its own relative thickness, which is what we did. They also assume that the growth had come to its end [Lee et al. 2016, Section 5.1.1 Testing the Model Hypothesis] when it was measured. If it had not, a thickness that is too small is no evidence against the rule.

**The people.** The pressures are the same as in the introduction, and it is the only study of people that the review names for this table. The review gives 9 and 17 mm for their walls and the summary of the original 8 and 15 mm, a difference that we cannot explain. The stress calculated from their own measurements was normal, and our estimate from the thickness is 0.87. This is no evidence against the rule, because our estimate assumes that the chambers of both groups had the same radius.

**To remember.** More pressure goes with a thicker wall in all these groups. That the stress returns exactly to its old value is a useful first guess. In the six patients the stress was near normal. For the other groups we know only the thickness, and this does not confirm the rule.

## 3. Growth and renewal

**In short.** Under a higher load two things happen in a wall. It adds material, which lowers the stress. It also replaces old fibres by new ones, and this makes the present, stretched length the new normal length. The first makes the wall thicker, and the second lets the chamber become wider.

In the calculation of §2 the wall only gained material. Living tissue also renews what it has. The difference becomes clear with a rubber band that carries a weight. The weight is doubled, and the band stretches further.

- **Growth.** A second band is laid beside the first. Each now carries what the first carried before, and both return to the old length.
- **Renewal.** The stretched band is replaced strand by strand. New strands are inserted at the present length and with the usual tension, so the longer length becomes the normal one. The number of strands has not changed, and together they still have to carry the doubled weight. The band stretches again, and the renewal continues from there.

Growth can thus bring the process to an end. Renewal alone cannot, unless something else takes over a part of the load. If the old weight returns, the band of the second case stays longer, because it never gained a strand. In the small model of a wall, which gains mass as well, the size returns almost completely (last box of §4). In a wall both happen at the same time. Whether it ends thicker, wider, or not at all depends on their speeds, and this is the subject of §4.

A real wall lays down new collagen in a stretched state, a so-called *prestretch*. This keeps the wall under tension although all its fibres are replaced again and again.

### Two families of models

**Growth with a prescribed direction.** The older family divides the change of shape into a part from growth and an elastic part. It is called kinematic growth. The modeller writes down how much the tissue grows, in which direction, and often also where the growth must stop. Such models have reproduced both a thicker wall under high pressure and a wider chamber under too much filling [Lee et al. 2016, Section 4.2 Volumetric growth theory]. This is less than it seems, since the directions were put in for this purpose. The method is quick, and its rule for the growth is typically chosen by plausibility [Cyron and Humphrey 2017, Section 3.1 Kinematic growth models] and does not follow from the renewal of the tissue.

**Separate parts, each renewed in its own time.** The second family treats the wall as a mixture of muscle, collagen, and elastin that move together. It is called the constrained mixture model. Every part has its own preferred stress, mean life, and rate of production. Growth and renewal then follow from the same rules, and no direction is prescribed. The price is a long list of constants. A strict version also has to remember every layer of fibres ever laid down. In one simulation of two ventricles this came to 12,000 stored states at each point after 2,400 steps [Gebauer et al. 2024, Section 4.3 Results]. A simplified version keeps only an average for each part. In a simulated aneurysm of a model aorta it gave, for moderate deformations, nearly the same result [Cyron et al. 2016, 3.2. Active enlargement of abdominal aortic aneurysms] with about a tenth of the work.

|                                    | Kinematic growth                      | Constrained mixture                                                               |
|:-----------------------------------|:--------------------------------------|:----------------------------------------------------------------------------------|
| What is prescribed                 | amount and direction of the growth    | preferred stress, mean life, and production of each part                          |
| Can the shape at the end surprise? | only within the prescribed directions | yes                                                                               |
| Is old material replaced by new?   | no                                    | yes                                                                               |
| Main difficulty                    | the rule is a guess                   | many constants, taken mostly from vessels in the models of the heart that we read |

The two families of growth models in a short comparison (ours).

The two equations of the small model

The next section uses a small model of the second family. It has one kind of fibre, spread evenly in the plane of a thin wall. Let $M$ be the mass of the fibres divided by its first value, and $\lambda_r$ their length without excess tension, also divided by its first value. The stress $\sigma$ has a preferred value $\sigma_h$. With the time $s$ in days,

$$
\frac{\mathrm dM}{\mathrm ds} = M\,k_\sigma\,\frac{\sigma-\sigma_h}{\sigma_h}, \qquad \frac{\mathrm d\lambda_r}{\mathrm ds} = \frac{\lambda_r}{T}\,\frac{\sigma-\sigma_h}{\beta\,\sigma_h} .
$$

The first equation is growth. The *gain* $k_\sigma$ says how strongly the cells answer to excess stress. The second is renewal with the mean life $T$. New fibres always enter with the preferred stretch, so the excess stretch of the whole decays with $1/T$. The number $\beta$ translates excess stress into excess stretch: a stretch of 1% raises the stress by $\beta$ per cent. The second equation holds for small deviations, and our calculations use the full relation between stress and stretch.

The fibres follow a published law for collagen, with an exponent of 11.2 [Gebauer et al. 2024, Section 5.3 Computational costs] and a preferred stretch of 1.062 [Gebauer et al. 2024, Section 5.3 Computational costs]. This gives $\beta = 26$.

> **Calculation.** Stiffness of the fibres relative to their stress: Stress ∝ x² (x² − 1) e^(11.2 (x² − 1)²) with the stretch x; At x = 1.062 a further stretch of 1% raises it by 26.1%, for small steps

**Growth alone.** Without renewal $\lambda_r$ stays 1. The higher pressure first stretches the sphere by 0.7%, and the stress of the fibres rises by 19%. Mass is added until the stress is normal. The radius then returns to its old value, and the wall is 16.7% thicker. This is the calculation of §2, but now the constant radius is a result.

**To remember.** A constant radius can be assumed, as in §2, or it can follow from a model without renewal. In both cases ask what would hold the radius if the tissue were renewed.

**To remember.** New mass beside the old brings the old radius back. Renewal lets a wall stay wide as long as the load lasts. A model without renewal shows a wider chamber only if its rule prescribes growth in this direction.

## 4. When the growth does not end

**In short.** A wider sphere has to carry more load at the same pressure. If new mass lowers the stress faster than renewal widens the chamber, the growth comes to an end. Otherwise it runs on, although the pressure no longer changes. In our small model a single number decides this. In a published model of a ventricle the same trend holds, but the limit is a different one, so the number must not be used for a heart.

### A race between two rates

Suppose that the pressure in our thin sphere has risen, and that its fibres now carry 10% more stress than they prefer. What happens in one mean life of the fibres? We use a published law for collagen fibres (see the last box of §3). In it, 1% more stretch means 26% more stress.

The *gain* says how much mass the wall adds during one mean life, relative to the excess stress. With a gain of 0.2, an excess of 10% lets the mass grow by 2%. This lowers the stress by 2%. In the same time renewal turns the present stretch into the new normal length. An excess stress of 10% corresponds to an excess stretch of 10 ÷ 26 = 0.38%, and the radius grows by this amount. A wider sphere loads its wall more for two reasons. The radius in the formula of §2 is larger, and the same mass is spread over a larger surface, so that the wall becomes thinner. Together the stress rises with the third power of the radius, here by 1.15%.

> **Calculation.** One mean life of the fibres: Growth at a gain of 0.2: 0.2 × 10% = 2.0% more mass, so the stress falls by 2.0%; Renewal: 10% ÷ 26.1 = 0.38% more radius, so the stress rises by 3 × 0.38% = 1.15%; At a gain of 0.1: 1.0% down and 1.15% up

|                                       |                            Gain 0.2 |                          Gain 0.1 |
|:--------------------------------------|------------------------------------:|----------------------------------:|
| Stress falls through new mass         |                               −2.0% |                             −1.0% |
| Stress rises through the wider radius |                              +1.15% |                            +1.15% |
| Sum                                   |                              −0.85% |                            +0.15% |
| Result                                | the excess shrinks, the growth ends | the excess grows, there is no end |

Our thin sphere with an excess stress of 10%, changes during one mean life, in a first estimate.

The growth ends if

$$
\text{gain} > \frac{n}{\beta} .
$$

Here $\beta = 26$ is the stiffness of the fibres relative to their stress, and $n$ says how the load depends on the radius. It is 3 for a sphere and 2 for a long tube. The limit is 0.115 for the sphere and 0.077 for the tube. The gain is low if the cells answer weakly each day, or if the renewal is fast. A weak answer, a fast renewal, and soft fibres therefore favour a widening without end. A review of such models names the same three [Cyron and Humphrey 2017, Section 4.2 Mechanobiological stability].

> **Calculation.** Limits of the gain: Sphere: 3 ÷ 26.1 = 0.115; Long tube: 2 ÷ 26.1 = 0.077

**Figure 1.** **The gain decides whether the wall stops growing, and renewal decides whether the radius returns.** Left: radius, thickness, and fibre stress of a thin sphere after the pressure has risen from 120 to 140 mmHg, over 100 mean lives of the fibres. Right: the final radius for each gain, with the range without an end shaded. *Try:* lower the gain from 0.2 to 0.12. The radius now ends 73% larger instead of 6%, and only after a very long time. At 0.1 there is no end. Then switch the renewal off, and the old radius returns at any gain. Finally choose the tube, whose limit lies lower. *Simplified:* one kind of fibre, a thin wall, a constant pressure, and a law for collagen from models of vessels. The gain of 0.2 is our choice.

With a gain of 0.2, the sphere ends 6% wider and 24% thicker. The wall thus becomes thicker than the 17% of §2, because it also has to carry the wider chamber. Close to the limit the end state is far away from the start. A growth that ends is therefore not the same as a healthy adaptation.

The model gives no reliable time, because the time depends on two assumptions. The first is the mean life. With a gain of 0.2, a small excess stress falls to 37% in about 10 mean lives. For a mean life of 15 days, as in published models of vessels, this means five months. For collagen of the healthy heart the reported rates of renewal differ widely: about 0.6% per day, and up to 1 to 6% [Niestrawska et al. 2020, Collagen]. With 6% the process takes about half a year, and with 0.6% almost five years.

> **Calculation.** Time until the excess stress has fallen to 37%: 10.4 mean lives at a gain of 0.2; Mean life of 15 days: 10.4 × 15 = 156 days; 0.6% per day: 1 ÷ 0.006 = 167 days, and 10.4 × 167 = 1,740 days = 4.8 years

The second assumption is that the gain per mean life stays at 0.2. If instead the cells answer each day as strongly as with a mean life of 15 days, the gain at 0.6% per day is 2.2, and the process takes 70 days in place of almost five years.

> **Calculation.** Time if the daily answer stays the same: Gain: 0.2 × 167 ÷ 15 = 2.2; (1 − 0.115) ÷ (2.2 − 0.115) = 0.42 mean lives; 0.42 × 167 = 70 days

### Comparison with a model in three dimensions

Gebauer et al. calculated the growth of a left ventricle with muscle, collagen, and elastin (Gebauer et al. 2022). The shape is an idealised ellipsoid with the size of the heart of one healthy woman [Gebauer et al. 2022, Section 3 Numerical examples]. Constants of the material for such a model of the heart muscle did not exist, so the authors took them and the preferred stretches from a model of vessels [Gebauer et al. 2022, Section 3 Numerical examples]. They raised the pressure in the ventricle and asked for each gain whether the growth ends. A higher gain enlarged the range of pressures with an end [Gebauer et al. 2022, Section 3.2 Mechanobiological stability], as the race above suggests. The limits themselves do not agree with ours.

| Gain | Pressure raised from 120 to | Study                                                                 | Our sphere |
|-----:|----------------------------:|:----------------------------------------------------------------------|:-----------|
| 0.05 |                    135 mmHg | end [Gebauer et al. 2022, Section 3.2 Mechanobiological stability]    | no end     |
|  0.1 |                    140 mmHg | end [Gebauer et al. 2022, Section 3.2 Mechanobiological stability]    | no end     |
|  0.1 |                    180 mmHg | no end [Gebauer et al. 2022, Section 3.2 Mechanobiological stability] | no end     |
|  0.2 |                    225 mmHg | no end [Gebauer et al. 2022, Section 3.2 Mechanobiological stability] | end        |

Does the growth come to an end? The study compared with our small model.

Two of the four cases disagree. The two that agree are no support for our limit, because “no end” written in every row would agree as often. In our sphere the limit does not depend on the pressure at all, and in the study it does. One reason is known from the study itself. The heart there is held by springs that stand for the tissue around it. Stiffer springs take over more of the load [Gebauer et al. 2022, Section 3.2 Mechanobiological stability] and enlarge the range with an end [Gebauer et al. 2022, Section 3.2 Mechanobiological stability]. Our sphere has no surroundings, and no elastin either, which is not renewed and holds on to the old shape. How much each of these contributes we have not separated. More support can explain the first two rows only. In the last row the study is the less stable one, and for this we have no explanation.

**The shape differs too.** Our sphere becomes thicker whenever its growth ends, because its single kind of fibre can regain its stress in no other way. In the study, at 140 mmHg, the wall at the end was thinner by 12% [Gebauer et al. 2022, Section 3.2 Mechanobiological stability] and the chamber wider by 20% [Gebauer et al. 2022, Section 3.2 Mechanobiological stability]. In a thin wall this means that the average stress is 1.6 times as high as before. The muscle fibres have nevertheless returned to their preferred stress. The rest must be carried by collagen, elastin, and the springs. The study thus shows that “the stress returns to normal” can mean a thinner wall, once there is more than one part to carry the load.

> **Calculation.** Average stress in the wall of the study: Pressure × diameter ÷ thickness: 1.167 × 1.20 ÷ 0.88 = 1.59, by the formula for a thin wall

Why the limit is n/β

Let $S$ be the logarithm of the fibre stress divided by its preferred value, $m = \ln M$, $l$ the logarithm of the radius divided by its first value, and $l_r = \ln\lambda_r$. The pressure has risen by the factor $\gamma$.

The balance of forces in a sphere gives stress ∝ pressure × radius ÷ thickness, and the thickness is mass divided by the square of the radius. The stress therefore goes with $\gamma\,r^3/M$, and in a long tube with $\gamma\,r^2/M$. In logarithms,

$$
S = \ln\gamma + n\,l - m, \qquad S = \beta\,(l - l_r) .
$$

The second equation says that the stress follows the elastic stretch. For small $S$ the equations of §3 become $m' = k_\sigma S$ and $l_r' = S/(\beta T)$. Eliminating $l$ leaves

$$
\Bigl(1-\frac n\beta\Bigr)\,S' = -\Bigl(k_\sigma T-\frac n\beta\Bigr)\frac ST .
$$

The excess stress decays if $k_\sigma T > n/\beta$, provided that $\beta > n$. The product $k_\sigma T$ is the gain of the text. For 0.2 the time constant is $(1 - 0.115)/(0.2 - 0.115) = 10.4$ mean lives.

At the end $S = 0$. Dividing the two slow equations gives $m = k_\sigma T\beta\,l_r$ at all times, and the radius follows as

$$
\frac{r_\infty}{r_0} = \gamma^{1/(k_\sigma T\beta-n)} .
$$

This holds for small changes. At 0.13 it gives +48%, and the full equations give +31%.

**To remember.** The end state depends on the way there. Many combinations of radius and thickness give the preferred stress, and the ratio of the two rates selects one of them.

Taking the pressure away again

If the pressure returns to 120 mmHg after our sphere has come to its end, radius and thickness end 1.6% below their first values. In the study, too, the return from 140 mmHg was almost complete. The chamber ended 1.6% narrower [Gebauer et al. 2022, Section 3.3 Reversal] and the wall 2.0% thicker [Gebauer et al. 2022, Section 3.3 Reversal].

After growth without an end the result depended on the time. When the pressure of 180 mmHg was removed after 150 days, a wall 10% thicker [Gebauer et al. 2022, Section 3.3 Reversal] and a chamber 8% narrower [Gebauer et al. 2022, Section 3.3 Reversal] than at the start remained. These are results of a model, and its times follow from the mean lives that were put in.

In people, the return can be compared with the values that a review quotes for patients whose narrowed aortic valve was replaced. The wall measured 1.27 cm before [Niestrawska et al. 2020, Funding, ‘Statement of Significance’] the operation, 1.05 cm after about two years [Niestrawska et al. 2020, Funding, ‘Statement of Significance’], and 0.96 cm after almost seven [Niestrawska et al. 2020, Funding, ‘Statement of Significance’], compared with 0.78 cm [Niestrawska et al. 2020, Funding, ‘Statement of Significance’] in people without the disease. The table does not give the number of patients. The pressure in the ventricle had fallen from 202 to 138 mmHg at the second measurement and was 135 mmHg at the last one, compared with 118 mmHg in the people without the disease. This is still 17 and 14% more, about as much as in our running example. The wall became thinner over years. By the rule for a thin wall in §2 it would not return to 0.78 cm at this pressure, but to about 0.78 × 135 ÷ 118 = 0.89 cm (our calculation). Whether it had come to its end at the last measurement cannot be said.

**To remember.** Do not expect a wall to return at the speed at which the pressure falls. How far and how fast it returns was measured in patients, and our small model was not made to predict it.

**To remember.** Whether growth ends depends on a race between new mass and renewal. A small model shows the race. The limit for a real heart depends on everything that shares the load, and nobody has measured it in the papers that we hold.

## 5. Arteries and aneurysms

**In short.** By two simple rules, an artery follows the flow with its radius and the pressure with its thickness, although an adult artery cannot do so perfectly. An aneurysm is a place where the wall widens. In many models it begins with the loss of elastin, which adults cannot replace. The collagen then has to carry more, and the same race between growth and renewal decides whether the widening stops.

### An artery adapts

A long tube obeys the same rules as the sphere, with one addition. The cells on its inner surface feel the friction of the blood, the wall shear stress of Lecture 2. Two simple rules follow if both stresses are to stay as they were (Humphrey 2021):

- **More flow makes the artery wider.** The friction depends on the flow divided by the third power of the radius. For twice the flow the radius has to grow by 26%. [Calculation: Radius that keeps the friction: Friction ∝ flow ÷ radius³; Twice the flow: 2^(1/3) = 1.26]
- **More pressure makes the wall thicker,** in proportion to pressure times radius, as in §2.

The aorta indeed thickens under a lasting high pressure [Cyron and Humphrey 2017, Section 2.1 Tensional homeostasis]. The review does not name the species. The adaptation of an adult artery cannot be perfect [Humphrey 2021, 4.1. Adaptations – Axial Extension, Flow, Pressure], because its elastin is not replaced.

### What starts an aneurysm in a model

An aneurysm is a local widening of an artery. Common to those of the aorta and the brain are the loss of elastic fibres, the loss of muscle cells or of their pull, and a rebuilding of the collagen [Humphrey 2021, 4.2. Aneurysms – Intracranial and Aortic]. The causes and the mechanics differ [Humphrey 2021, 4.2. Aneurysms – Intracranial and Aortic] from place to place. A model starts from one of the three changes, and often it removes elastin in one place.

The small model of §4 shows how this can be enough if the gain is low. Suppose that elastin carries a third of the load in a tube, and that it is lost. The collagen now has to carry one and a half times as much as before, as if the pressure had risen from 120 to 180 mmHg. The pressure itself has not changed at all. The figure of §4 shows what follows. Choose the tube and 180 mmHg. With a gain of 0.2 the tube ends 11% wider. With 0.1 it ends 50% wider, and with 0.07 the widening has no end. The third is our assumption, and the numbers belong to our small model. In it the whole tube loses its elastin, whereas in an aneurysm the wall beside it helps to hold.

> **Calculation.** Load on the rest of the wall: Elastin carried 1/3, the other fibres 2/3; 1 ÷ (2/3) = 1.5, and 180 ÷ 120 = 1.5

Published simulations show a similar pattern, although not all equally clearly:

- **Aneurysms of the brain** widened without limit when the gain was small, and stopped when it was larger [Humphrey 2021, 4.2. Aneurysms – Intracranial and Aortic]. This comes from a review by the group that built the model.
- **Aneurysms of the abdominal aorta** ran on without limit in a first model [Humphrey 2021, 4.2. Aneurysms – Intracranial and Aortic]. In a later one they could stop [Humphrey 2021, 4.2. Aneurysms – Intracranial and Aortic], above all with a higher production of collagen.
- **An aneurysm of the ascending aorta** was simulated over 15 years with a shape from the CT scan of one patient (Ghavamian et al. 2020). Faster production of collagen gave less widening [Ghavamian et al. 2020, 3.4. Aneurysm Growth]. The authors conclude, however, that this rate had no major influence on diameter and thickness [Ghavamian et al. 2020, 3.4. Aneurysm Growth]. The wall was thinnest where the elastin had been removed [Ghavamian et al. 2020, 3.4. Aneurysm Growth].
- **In the chest,** cells that no longer sense the load correctly could do as much harm as the loss of elastin [Humphrey 2021, 4.2. Aneurysms – Intracranial and Aortic] in another model.

Two reviews therefore suggest that an aneurysm that keeps widening is growth without an end in the sense of §4 [Humphrey 2021, 5.4. Mechanobiological Stability]. In favour of this idea they name that renewal is faster in aneurysms [Cyron and Humphrey 2017, Section 4.2 Mechanobiological stability] and that people with stiffer arteries, such as those with diabetes, have a lower risk of rupture [Cyron and Humphrey 2017, Section 4.2 Mechanobiological stability]. Both reviews share an author who also developed the idea. It fits the observations, and it remains a hypothesis, because the same observations can have other causes. A faster renewal, for example, could also be a consequence of the widening.

What a faster renewal does can be estimated. By the review quoted in the background, the half-life of arterial collagen can fall from about 65 to 17 days in high blood pressure. If the cells answer each day as strongly as before, the gain per mean life falls to about a quarter, for example from 0.2 to 0.05. In our tube this turns an end into no end. In a living artery the daily response may change as well, and the outcome is open.

> **Calculation.** Gain at a faster renewal: The gain is the daily response times the mean life, and the mean life goes with the half-life; 17 ÷ 65 = 0.26; 0.26 × 0.2 = 0.05, below the limit of 0.077 for the tube

The size at which doctors act, and what networks have learned from simulated aneurysms, are subjects of lecture hc5 (§§3 and 4) of the series on physics-informed learning. The models of this section give no advice about a patient.

**To remember.** The loss of a part that cannot be replaced acts like a higher load on everything else. Whether the widening stops depends in our small model on how quickly collagen is produced, how fast it is renewed, and how stiff it is. The published models do not agree on how much the production counts.

## 6. What was tested

**In short.** In the papers that we hold, no growth model was used to say how a heart or an aneurysm will change and then compared with later measurements in the same patients. Most of the comparisons are fits, or comparisons of the direction of a change. One simple model of the heart is reported to have predicted the results of studies that had not been used for it. A few directions were calculated before an experiment showed them, as for aneurysms in mice. For a ventricle under too much pressure, one detailed model gives a thinner wall where experiments show a thicker one.

For every result of a growth model three questions have to be kept apart. What was the model adjusted to? What did it then predict? And with what was the prediction compared?

| Study                                                     | Adjusted to                                                                                                                   | Calculated afterwards                               | Compared with                                                                                                           |
|:----------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------|
| Ventricle, simple formula, Lee et al. 2016                | nothing for the end state                                                                                                     | thickness that keeps the stress                     | hearts of animals and people without and with high pressure (§2)                                                        |
| The same model, course in time                            | rats up to 150 days after birth [Lee et al. 2016, Section 5.1.2 Model Calibration and Validation]                             | nothing further                                     | nothing, the authors ask for independent measurements [Lee et al. 2016, Section 5.1.2 Model Calibration and Validation] |
| Ventricle in three dimensions, Gebauer et al. 2022        | nothing, constants mostly from vessels                                                                                        | growth at 140 and 180 mmHg, and the return          | the kind of change only [Gebauer et al. 2022, Section 4.5 Experimental validation]                                      |
| Both ventricles, Gebauer et al. 2024                      | nothing, constants mostly from vessels                                                                                        | the same two pressures                              | another way of calculating the same model                                                                               |
| Model aorta with loss of elastin, Cyron et al. 2016       | nothing                                                                                                                       | widening over years                                 | another model                                                                                                           |
| Aneurysm in the chest, Ghavamian et al. 2020              | stiffness of tissue removed from the same patient [Ghavamian et al. 2020, 4. Discussion], other constants from earlier papers | 15 years of growth, with an assumed loss of elastin | nothing                                                                                                                 |
| Aneurysm in the chest, Mousavi et al. 2019 (summary only) | the summary does not say                                                                                                      | growth after a local loss of elastin                | not yet, planned with images over years [Mousavi et al. 2019 (abstract), ¶4]                                            |

What the growth models of this lecture were adjusted to and compared with.

A word on “patient-specific”. It usually means that the shape comes from one patient, and sometimes the stiffness as well. The constants of the growth itself, such as gain and mean life, come from elsewhere. In the study of the aneurysm above, the shape and the stiffness belong to a person, and the loss of elastin is assumed. The end of the simulation is then an example and no forecast for this person.

### Thinner in the model, thicker in the experiment

A clear test in our papers concerns the direction only. In the three-dimensional model of §4, higher pressure in the ventricle led to a wider chamber with a thinner wall. The authors point out themselves that experiments in which the aorta of an animal is narrowed typically show a thicker wall within days to weeks [Gebauer et al. 2022, Section 4.4 Phenotype]. The seven groups of §2 agree with these experiments.

The contradiction holds for this model, for this load, and for this direction. It is no verdict on all growth models, nor on all patients:

- **Models with a prescribed direction** make the wall thicker under pressure. They were built to do so, and this counts little as evidence.
- **Our small sphere** makes it thicker as well, since it has only one way to regain its stress.
- **In patients,** the picture is mixed. One survey that the authors cite found the wider form more often than the thicker one [Gebauer et al. 2022, Section 4.4 Phenotype]. Other diseases often take part in this.

The authors see one possible reason. Their model reacts to the end of the contraction only and cannot distinguish too much pressure from too much filling [Gebauer et al. 2022, Section 4.4 Phenotype]. In people the two differed in the study of the introduction, which compared 18 patients with too much filling, 6 with too much pressure, and 6 people without heart disease at one time. In the patients with too much filling the relation of thickness to radius was normal [Grossman et al. 1975 (abstract), ¶4] and the stress at the end of filling was raised, while that at the peak of the beat did not differ significantly from the people without heart disease [Grossman et al. 1975 (abstract), ¶4]. With too much pressure the stress was normal both at the end of filling and at the peak of the beat.

The rules for a prescribed growth have limits as well. In a comparison of eight such rules, only some could show features of both loads [Niestrawska et al. 2020, Kinematic growth theory].

The comparison of eight rules

The rules that could show features of both loads used several inputs that were largely independent of each other [Niestrawska et al. 2020, Kinematic growth theory]. In the simulations none returned to its preferred state under a prescribed force [Niestrawska et al. 2020, Kinematic growth theory], although some did when the stretch was prescribed. A prescribed force means that the load on the tissue stays the same, however much it grows. We know this comparison only through a review (Niestrawska et al. 2020). Gebauer et al. describe it differently, with six rules and a mixture of both loads [Gebauer et al. 2022, Section 4.2 Mechanobiological stability].

### One model of the heart tested on other studies

The most favourable report on the heart concerns a simple model. A ventricle described by its elastance (see Lecture 3 §4) was joined to a small loop of the circulation and to a prescribed rule of growth. After its authors had reproduced the results of several experiments with it, they report that the model predicted the results of independent studies [Niestrawska et al. 2020, Kinematic growth theory] with too much pressure, with too much filling, and after an infarction, the death of a part of the muscle. By the standard of this section this is a test, although not in the same patients. We know it only through a review (Niestrawska et al. 2020), which gives neither the species nor the size of the error.

### Models of arteries and animal experiments

For arteries, a review by the author of many of the models reports several comparisons with experiments and with patients (Humphrey 2021). Four of them show how different such tests are:

- **A direction foreseen.** A simulation had shown that more production of collagen slows the widening of an aneurysm. An experiment in mice with this result came afterwards [Humphrey 2021, 4.2. Aneurysms – Intracranial and Aortic]. This is a real prediction, of a direction and not of an amount.
- **A course foreseen in a grown vessel.** For vessels that grow from an implanted scaffold, the models predicted that an early narrowing would disappear by itself [Humphrey 2021, 4.7. Tissue Engineered Vascular Grafts (TEVGs)]. The author reports a confirming study before use in patients that lasted 1.5 years [Humphrey 2021, 6. CLOSURE]. The review gives neither the species nor the size of the error.
- **A model that had to be adjusted again.** One model described the aorta in the chest of normal mice, in which a hormone (angiotensin II) had raised the blood pressure, after inflammation had been added to its rules. For genetically changed mice that are prone to atherosclerosis, under the same hormone, its gains and rates had to be changed [Humphrey 2021, 4.6. Inflammation – Homeostatic and Pathologic]. The author attributes this to their stronger inflammation. The review does not give the number of mice. The constants could thus not be carried from one group of mice to the other.
- **Data from people.** Data on human aneurysms of the abdominal aorta could be described well [Humphrey 2021, 4.2. Aneurysms – Intracranial and Aortic] by a mixture model. The review does not say whether constants were adjusted to these data or whether the same patients were followed. We do not hold the original study.

### A patient measured twice, and models that learn

Lecture 8 §5 described a patient with a new valve between the right ventricle and the lungs. The filled right ventricle measured 192 mL before the operation. A model of the first beats afterwards gave 161 mL, and 134 mL were measured 15 months later. The authors attribute the rest to growth in reverse during these months [Inverse analysis of a 3D–0D closed-loop model, Prediction assessment]. This may be right. Nobody measured in the first days, however, and no growth was calculated. It is an explanation, and it is not a test of a growth model.

A preprint of 2026, of which we know only the summary, combines growth models with learning. The authors simulated 200 aneurysms of the abdominal aorta, enlarged this set by interpolation [Jahani et al. 2026 (abstract), ¶4], and used it together with images over time from 25 patients [Jahani et al. 2026 (abstract), ¶4] to train and check four learned models. The best one reached an R² of 0.92 for the largest diameter [Jahani et al. 2026 (abstract), ¶4]. The summary does not say how many patients were kept apart for the check. It also gives no comparison with the guess that an aneurysm keeps its last rate of growth. What was checked is the learned model. Whether the growth model behind it describes the patients is a different question.

**To remember.** Fitting one course, copying a direction, and agreeing with another model are no predictions. A test needs measurements that were not used for the model, and a simple guess for comparison. A forecast about patients has to be fixed before anybody looks at the later measurement in the same patients.

## 7. Summary

**In short.** A growth model takes one number or a few for the load from the heartbeat and changes the wall over days. New mass lowers the stress, and renewal lets a widening last as long as the load does. If the first is fast enough, the process ends. In our calculation, a thin wall that keeps its stress at one sixth more pressure becomes 17% thicker if its radius stays, and this constant radius is an assumption. Hearts under high pressure have thicker walls in all groups that we could compare, by amounts that often differ from the rule. No growth model in our papers has been tested on its forecast for the same patients.

- **Two clocks.** The beat and the growth are calculated in turn. What passes from one to the other, one number or a few, is a choice of the modeller.
- **The simple rule.** In a thin wall, the thickness rises with pressure times radius, by 17% in our example. In a thick wall the answer depends on which stress is kept: 14 or 21% in our example.
- **Growth and renewal.** In the small model, growth alone brings the old radius back, and renewal turns the stretched length into the normal one. Together they decide the shape at the end.
- **The race.** In our thin sphere of collagen fibres the growth ends above a gain of 0.115, and in a tube above 0.077. In two of four combinations of gain and pressure, a published model of a ventricle in three dimensions gives the opposite answer to our sphere on whether the growth ends. The numbers are no limits for a heart.
- **Aneurysms.** Lost elastin loads the rest of the wall, without any change of the pressure. More collagen production slows or stops the widening in some of the models described, and in one its influence was small.
- **Evidence.** One simple model of the heart is reported to have predicted the results of independent studies, in a test by its own authors, but we know neither the species nor the error. The slowing of aneurysms by more collagen was calculated before it was found in mice. For one detailed model the wall becomes thinner under high pressure where experiments show a thicker one. Most constants come from vessels, from animals, or from other models.

|                                   | Prescribed growth                                                                    | Growth and renewal of each part                                                                                                                                                                   |
|:----------------------------------|:-------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **What does it calculate?**       | The shape after growth along prescribed directions                                   | Shape, composition, and stress over time, and whether the change ends                                                                                                                             |
| **What does it leave out?**       | Renewal, and changes of the material unless they are added                           | Causes other than load, such as inflammation, unless they are added. Often also the changing load itself                                                                                          |
| **Which data does it need?**      | Shape, load, stiffness, and a rule with its limits                                   | The same, and for each part its share, prestretch, mean life, and gain                                                                                                                            |
| **When is a simpler one enough?** | If only the thickness at an unchanged radius is asked: pressure times radius by hand | If the question covers hours or a day, no growth is needed. A sphere or a tube shows how gain and stiffness act on the race. It does not show whether a real wall becomes thicker or thinner (§4) |

The four questions of the series for the two families of growth models.

## 8. Open questions

- **What do the cells of the heart keep constant?** Peak stress, stretch at the end of filling, and stiffness are all in use. An experiment would have to change one of them and hold the others, which is difficult in a beating heart.
- **How large is the gain in a living wall?** None of the papers that we hold measures it in people. Two measurements of a wall over time are not enough, because the wall has several parts, each with its own growth and renewal. The composition would have to be known as well.
- **Which growth ends, and which does not?** Some aneurysms reach a new stable size, and others keep widening [Cyron and Humphrey 2017, Section 2.4 Pathologic growth and remodeling]. Whether the race of §4 separates them has not been tested on patients in our papers.
- **What does the changing load do?** A stiffer artery raises the pressure at the heart, the heart grows, and its pressure changes again. Models with a constant load leave this loop out.
- **When does a thicker heart become a wide one?** Patients can pass from a thickened to a widened ventricle [Niestrawska et al. 2020, Introduction], and why this happens is not clear [Niestrawska et al. 2020, Introduction]. A model could show which of the possible causes is sufficient.

## 9. Check yourself

**Explain**

1.  The pressure in a thin sphere rises and stays high. The wall adds material and renews nothing. Why does the radius return to its old value?
2.  Why can the loss of elastin start a widening although the blood pressure is normal?

**Estimate**

3.  The pressure in a ventricle rises from 120 to 150 mmHg. How much thicker does a thin wall have to become to keep its stress, first with the same radius and then with a radius that is 5% larger?
4.  In a sphere, the fibres have a relative stiffness of $\beta = 15$. Where is the limit of the gain, and does a gain of 0.18 lead to an end?
5.  The growth in a model settles in 8 mean lives. The authors used a mean life of 15 days. Collagen with a half-life of 100 days would give which time?

**Diagnose**

6.  A paper reports that its growth model “predicts the thickening of the heart in high blood pressure within 3%”. The growth was allowed in the direction of the thickness only, and its rate was adjusted to the same hearts. What does the 3% show?
7.  The pressure in a simulated ventricle rises and stays high. The muscle fibres return to their normal stress, the chamber is wider, and the wall is thinner than before. A colleague calls this impossible. Who is right?

**Decide**

8.  You want to know the pressure in the ventricle one day after the replacement of a narrowed valve. Do you need a growth model? And for the thickness after two years?

**Research**

9.  Derive the limit of the gain for a flat sheet that is pulled in one direction by a constant force. Its fibres lie along the force, and its mass is spread over the length.
10. Sketch a study that tests whether a growth model foresees the widening of an aneurysm better than a simple guess.

Answers

1.  The fibres keep their normal length. Once the added mass has brought the stress of each fibre back to its old value, each fibre also has its old stretch, and therefore the sphere has its old radius (§3).
2.  The elastin carried a part of the load. After its loss the other fibres have to carry this part as well. For them it is as if the pressure had risen (§5).
3.  The factor is 150 ÷ 120 = 1.25, so 25%. With the larger radius 1.25 × 1.05 = 1.31, so 31% (§2).
4.  The limit is 3 ÷ 15 = 0.20. The gain of 0.18 is below it, and the growth has no end in this model. Softer fibres need a stronger response (§4).
5.  The mean life is 100 ÷ ln 2 = 144 days, and 8 × 144 = 1,150 days, about three years. The authors’ value gives 120 days. The number of mean lives stays the same only if the gain per mean life does (§4).
6.  That a rate can be found with which the thickness fits. The direction was prescribed and the amount adjusted, so nothing was predicted. Hearts that were not used, or a later time in the same hearts, would be a test (§6).
7.  It is possible if the wall has several parts. Its average stress is then higher than before, and other parts or the surroundings carry the difference. With only one kind of fibre and no surroundings the colleague is right (§4).
8.  After one day hardly any growth has taken place, and a model of the heart in the circulation is enough. After two years the wall has changed, and leaving growth out is an error. Whether a growth model gives the right thickness has not been shown in the papers of this lecture, so its result has to be compared with measurements in earlier patients (§§1 and 6).
9.  The sheet has the length $\lambda$ and the mass $M$, so its cross-section goes with $M/\lambda$ and the stress with $\lambda/M$. Thus $n = 1$, and the limit is $1/\beta$. The derivation is that of §4 with $n = 1$.
10. One possibility: take patients with images at two times, and adjust shape and constants to these only. Write down the forecast for a third time, then measure. Compare the errors with the guess that the rate between the first two images continues. Report the patients who were operated on before the third image, because leaving them out favours slow growth. The number of patients has to be large enough to tell the two errors apart.

## 10. Limits of the evidence

**In short.** The lecture rests on reviews, on simulations, and on our own small model. Measurements in people come mainly from one summary of 30 patients and from the tables of two reviews. Single patients, and the images of 25 patients in a preprint, are added in §6. The evidence is enough to explain how growth models work and where they contradict experiments. It is too thin to say how well they foresee the course in a person.

- **Our sphere and tube.** One kind of fibre, a thin wall, constant pressure, no muscle that contracts, and no surroundings. The fibre law comes from vessels. The limits of 0.115 and 0.077 belong to this model.
- **The comparison in §2.** Pressures and thickness are known to us through the table of a review. The rule assumes an unchanged radius and a growth that had finished, and the table shows neither. It also does not say at which moment of the beat the walls were measured. The groups are small in number, and we cannot give the scatter within them.
- **Other people, not the same.** The patients of the introduction were compared with people without the disease, at one time. This shows a difference between groups and no course.
- **Reviews by the authors of the models.** The statements about aneurysms in §5 come largely from two reviews that share an author, who also developed several of the models.
- **Summaries only.** We could read only the summary of three papers: Grossman et al. 1975, Mousavi et al. 2019, and Jahani et al. 2026. Nothing beyond their summaries is claimed.

Table of evidence

This table lists the main published results on which the lecture rests, with the kind of evidence. Further published numbers stand in the text with their sources.

| Result                                                                                                           | Source                                                 | Kind of evidence                                                                   | Cases                                                                       |
|:-----------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------|:-----------------------------------------------------------------------------------|:----------------------------------------------------------------------------|
| Thicker wall and normal stress under high pressure, normal relation of thickness to radius with too much filling | Grossman et al. 1975 (summary)                         | measured in people, groups compared at one time                                    | 6 patients with too much pressure, 18 with too much filling, and 6 controls |
| Thicker wall in seven groups                                                                                     | Lee et al. 2016, table                                 | measured in animals and people, through a review                                   | six groups of animals, and the people of the first row                      |
| Wall becomes thinner again over years after a new valve                                                          | Niestrawska et al. 2020, table                         | measured in people, through a review                                               | one group, number not in the table                                          |
| Half-lives of collagen and elastin                                                                               | two reviews                                            | measured, species partly not stated                                                | not stated                                                                  |
| Tension returns in a gel with cells, two time constants                                                          | Cyron et al. 2016                                      | fit to published experiments in a dish                                             | two experiments, the first of them described in §1                          |
| Thinner wall and wider chamber at 140 mmHg, no end at 180                                                        | Gebauer et al. 2022                                    | simulation, constants mostly from vessels                                          | 1 idealised ventricle                                                       |
| 12,000 states per point after 2,400 steps                                                                        | Gebauer et al. 2024                                    | simulation                                                                         | 2 ventricles of 1 healthy woman                                             |
| Growth in independent studies of three loads predicted                                                           | Witzenburg and Holmes, through Niestrawska et al. 2020 | test by the authors of the model on other experiments, error and species not given | three studies                                                               |
| Simplified and strict mixture nearly the same                                                                    | Cyron et al. 2016                                      | one model against another                                                          | 1 model aorta                                                               |
| Faster collagen production, less widening, with a small influence in the first source                            | Ghavamian et al. 2020, and a review                    | simulation                                                                         | 1 patient’s aorta, and model vessels                                        |
| More collagen slows an aneurysm, first calculated, then found in mice                                            | Humphrey 2021                                          | simulation and later an experiment, through a review by the author of the model    | mice, number not given                                                      |
| Largest diameter with an R² of 0.92                                                                              | Jahani et al. 2026 (summary, preprint)                 | learned model, check not described                                                 | 200 simulations, 25 patients                                                |
| Right ventricle smaller after 15 months                                                                          | the study of a patient with a new valve                | measured, no growth calculated                                                     | 1 patient                                                                   |
| Numbers without a source in the text or in this table                                                            | ours                                                   | calculations with a sphere and a tube, and with the values of the published tables | made-up adult, and the groups of the tables                                 |

**To remember.** Only the rows with “measured” or with an experiment say something about living tissue. The others say what follows from assumptions.

**To remember.** Use growth models today to ask what would follow if a certain rule were true. A forecast for one person needs evidence that we did not find.

## Further reading

- Cyron and Humphrey (2017): a review of both families of models, with a clear account of prestress and of growth without an end (Cyron and Humphrey 2017).
- Humphrey (2021): twenty years of mixture models for arteries, told by the author of many of them (Humphrey 2021).
- Lee et al. (2016): growth models of the heart, with the simple model of §2 and its comparison with experiments (Lee et al. 2016).
- Niestrawska et al. (2020): what is known about muscle and collagen under too much pressure, and which models use it (Niestrawska et al. 2020).
- Gebauer et al. (2022): a ventricle in three dimensions, with an open discussion of what its results lack (Gebauer et al. 2022).
- Background module M6 S2 for the stress in the wall of a tube.
- Related lectures: Lecture 7 for the tension of the muscle, Lecture 8 for the loop that supplies the load and for the patient with the new valve, Lecture 10 §6 for the cost of a beat, Lecture 11 for the fit to one patient, Lecture 12 for the test of a prediction, and lecture hc5 of the series on physics-informed learning for the size of aneurysms and for networks trained on growth models.

## References

- Boyd 2022. Biomechanical rupture risk prediction with abdominal aortic aneurysm growth. https://pmc.ncbi.nlm.nih.gov/articles/PMC9834427/
- Cyron and Humphrey 2017. Growth and Remodeling of Load-Bearing Biological Soft Tissues. https://pmc.ncbi.nlm.nih.gov/articles/PMC5342900/
- Cyron et al. 2016. A homogenized constrained mixture (and mechanical analog) model for growth and remodeling of soft tissue. https://pmc.ncbi.nlm.nih.gov/articles/PMC8378243/
- Gebauer et al. 2022. A homogenized constrained mixture model of cardiac growth and remodeling: Analyzing mechanobiological stability and reversal. https://arxiv.org/abs/2203.12615
- Gebauer et al. 2024. Adaptive integration of history variables in constrained mixture models for organ-scale growth and remodeling. https://arxiv.org/abs/2404.09706
- Ghavamian et al. 2020. Computational Study of Growth and Remodeling in Ascending Thoracic Aortic Aneurysms Considering Variations of Smooth Muscle Cell Basal Tone. https://pmc.ncbi.nlm.nih.gov/articles/PMC7670047/
- Grossman et al. 1975 (abstract). ebi.ac.uk/europepmc/webservices/rest/article/MED/124746?resultType=core&format=json. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/124746?resultType=core&format=json
- Humphrey 2021. Constrained Mixture Models of Soft Tissue Growth and Remodeling – Twenty Years After. https://pmc.ncbi.nlm.nih.gov/articles/PMC8415366/
- Inverse analysis of a 3D–0D closed-loop model. Inverse analysis of patient-specific parameters of a 3D–0D closed-loop cardiovascular model with an exemplary application to an adult tetralogy of Fallot case. https://pmc.ncbi.nlm.nih.gov/articles/PMC12618424/
- Jahani et al. 2026 (abstract). ebi.ac.uk/europepmc/webservices/rest/article/PPR/PPR1268031?resultType=core&format=json. https://ebi.ac.uk/europepmc/webservices/rest/article/PPR/PPR1268031?resultType=core&format=json
- Lee et al. 2016. Mathematical Modeling of Cardiac Growth and Remodeling. https://pmc.ncbi.nlm.nih.gov/articles/PMC4841715/
- Mousavi et al. 2019 (abstract). ebi.ac.uk/europepmc/webservices/rest/article/MED/31201620?resultType=core&format=json. https://ebi.ac.uk/europepmc/webservices/rest/article/MED/31201620?resultType=core&format=json
- Navarrete et al. 2023. An inverse fitting strategy to determine the constrained mixture model parameters: application in patient-specific aorta. https://pmc.ncbi.nlm.nih.gov/articles/PMC10694237/
- Niestrawska et al. 2020. Computational modeling of cardiac growth and remodeling in pressure overloaded hearts—Linking microstructure to organ phenotype. https://pmc.ncbi.nlm.nih.gov/articles/PMC7311197/
