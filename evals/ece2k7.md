# ECE 20007 supplemental evaluation set

This set contains 72 original questions aligned with Purdue ECE 20007 (ECE 2k7) public course topics: 48 numerical checks and 24 multiple-choice diagnostics. Each topic has six questions. The [official-source research](ece2k7_sources.md) records the public lab outline, supporting media, source dates, and access limits. The detailed course site/manual requires Purdue authentication, so these questions do not claim to reproduce current semester assignments or lab numbering.

The cases use explicit connections and idealizations so they can be answered without private manuals or retrieval. Values and solutions were authored for this set. Source links establish topic relevance, not an official endorsement or answer key. This is an initial technical-accuracy and diagnostic benchmark; it does not by itself measure open-ended tutoring quality, physical lab performance, or retrieval quality.

## Running it

From `Model_Benchmarks/`, with the desired checkpoint already served:

```bash
python -m sweep.run_eval --ckpt ornith9b-bf16-base --k 0 \
  --base-url http://127.0.0.1:8000/v1 --kinds eval --levels off \
  --eval-file evals/ece2k7.jsonl --results-root results/ece2k7
```

Select the same file for pilot, gate, agreement, stress, and confirmation runs. For example, preview a pilot without submitting jobs:

```bash
python -m sweep.pipeline pilot --ckpt ornith9b-bf16-base \
  --eval-file evals/ece2k7.jsonl --results-root results/ece2k7 \
  --budgets results/ece2k7/budgets.json
```

Keep this dataset, its answers, and close paraphrases out of training and training-trace generation. Screen future training questions against it with the training pipeline's overlap checks; semantic disjointness from all existing training corpora has not been established. Use a new results root and regenerate evidence for this eval; placeholder-run grades, pilot budgets, gates, and frontier rows cannot be reused as evidence for it. Existing CLI defaults stay on the placeholder fixture.

## Grading and validation

All questions use existing deterministic rules; no judge is needed. Numeric answers use base SI values, strict signs, one final value, and normally 1% relative tolerance. The first-to-last sample-span question uses 0.01% to distinguish N intervals from N-1. Choice questions accept a final A-D letter and have balanced correct letters (six of each).

The JSONL stores `reference`, `solution`, source metadata, and positive/negative grading examples outside `messages`. The runner sends only `messages` to the model. All questions use the same system prompt as the existing placeholder set. Topic interleaving gives every topic two or three questions in the first 30 and four or five in the first 50; grading types are 20 numeric/10 choice and 33 numeric/17 choice respectively. These prefixes match the runner's pilot and MTP-check limits.

Run dataset/grader regression checks:

```bash
python -m pytest sweep/tests/test_ece2k7_eval.py -q
```

Those checks accept each key and alternate rendering, reject blank responses and stored common mistakes, reject all multiple-choice distractors, preserve subset coverage and distinct warmups, and grade a saved 144-record run to exactly 50% when keys and mistakes alternate. They verify grader compatibility; the answer calculations also require independent review. No real-model benchmark results are implied by these checks.

## Coverage

| Topic | Questions |
| --- | --- |
| dc measurement | 6 |
| circuit equivalents | 6 |
| scope waveforms | 6 |
| scope triggering | 6 |
| capacitors inductors | 6 |
| rc timing | 6 |
| rl transients | 6 |
| passive filters | 6 |
| operational amplifiers | 6 |
| sensors bridges | 6 |
| diodes rectifiers | 6 |
| transformers regulation | 6 |

## Questions and answer key

Ordered by topic here for review. The JSONL order interleaves topics for benchmark subsets.

### DC Measurement

#### ece2k7_dc_ammeter_connection

A powered low-voltage circuit has a resistor branch whose DC current you want to measure with a handheld DMM. Which procedure is correct?

- **A.** Turn the supply off, break the branch, insert the correctly configured DMM in series, then restore power.
- **B.** Put the DMM in current mode directly across the supply terminals.
- **C.** Leave the lead in the voltage jack and place current mode across the resistor.
- **D.** Measure current by connecting the DMM across the resistor in resistance mode while powered.

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** A

A current meter belongs in series and must use the proper current terminal/range. Across a source, its low input resistance can create a short.

#### ece2k7_dc_current_prefix

For an Ohm-law check, I put 9.9 V across a 3.3 kohm resistor and calculated 3 A. What current should I have calculated? Assume an ideal voltage source and resistor.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 3 mA

I = V/R = 9.9/3300 = 0.003 A; kohm introduces a factor of 1000.

#### ece2k7_dc_iv_slope

My resistor measurements are (I = 0.30 mA, V = 1.50 V) and (I = 0.80 mA, V = 4.00 V). I estimated the resistance as 2 kohm. What resistance follows from the slope delta-V/delta-I?

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 5 kohm

R = (4.00-1.50)/((0.80-0.30)*0.001) = 5000 ohm.

#### ece2k7_dc_power_rating

A resistor must have 12 V continuously across 470 ohm. For this exercise, require its rated power to be at least twice its calculated dissipation; ignore further temperature derating. What is the smallest listed rating that meets that rule?

- **A.** 0.25 W
- **B.** 1 W
- **C.** 0.5 W
- **D.** 0.125 W

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** B

Dissipation is 144/470 = 0.3064 W. The required rating is at least 0.6128 W, so 1 W is the smallest listed acceptable rating.

#### ece2k7_dc_resistor_power

A resistor has 8.0 V across it and a resistance of 2.0 kohm. I used V/R and called the result power. What is the actual dissipated power, assuming a steady DC voltage?

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 32 mW

P = V^2/R = 64/2000 = 0.032 W.

#### ece2k7_dc_series_drop

I connected 330 ohm and 680 ohm resistors in series across an ideal 10.1 V supply, with no other load. I think the voltage across the 680 ohm resistor is 3.3 V. Please check it.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 6.8 V

Series current is 10.1/(330+680) = 0.010 A; the 680-ohm drop is 6.8 V.

### Circuit Equivalents

#### ece2k7_equiv_loaded_source

A source is modeled by an ideal 9 V Thevenin voltage in series with 1 kohm. A 2 kohm load is connected across its output. I predict the load still sees 9 V. Please check its voltage.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 6 V

The load and source resistance form a divider: 9*2000/(1000+2000) = 6 V.

#### ece2k7_equiv_meter_loading

Two 10 kohm resistors form a divider across 12 V. A DMM with 10 kohm input resistance is connected from the midpoint to ground, in parallel with the lower resistor. The reading is 4 V instead of the unloaded 6 V. What best explains it?

- **A.** The meter input acts as an open circuit, so 4 V proves the supply is broken.
- **B.** The meter adds 10 kohm in series with the upper resistor and raises the output.
- **C.** The ideal divider must produce 6 V regardless of any load.
- **D.** The meter makes the lower leg 5 kohm, loading the divider and reducing its output to 4 V.

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** D

The loaded lower leg is 10 kohm || 10 kohm = 5 kohm, so Vout = 12*5/(10+5) = 4 V.

#### ece2k7_equiv_nodal_divider

In a DC circuit, node X connects through 2 kohm to an ideal +12 V node and through 3 kohm to ground. Nothing else connects to X. I obtained 4.8 V for X relative to ground. Please check the node voltage.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 7.2 V

(X-12)/2000 + X/3000 = 0, giving X = 7.2 V.

#### ece2k7_equiv_source_deactivation

When finding equivalent resistance in a linear circuit containing only resistors and ideal independent voltage/current sources, how do you deactivate the sources?

- **A.** Replace each ideal voltage source by an open and each ideal current source by a short.
- **B.** Replace all sources by short circuits.
- **C.** Replace each ideal voltage source by a short and each ideal current source by an open.
- **D.** Replace all sources by open circuits.

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** C

Zero voltage requires a short; zero current requires an open. This rule is for independent sources.

#### ece2k7_equiv_thevenin_resistance

A linear DC two-terminal network measures +6.0 V open-circuit and supplies 2.0 mA through a short from its positive terminal to its negative terminal. I think its Thevenin resistance is 12 kohm. Check the resistance.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 3 kohm

For a linear Thevenin source R_th = V_oc/I_sc = 6/0.002 = 3000 ohm.

#### ece2k7_equiv_two_source_node

Node X connects to +10 V through 2 kohm, to +4 V through another 2 kohm, and to ground through 1 kohm. Both sources are ideal and referenced to that ground. My nodal calculation gives 7 V. What is X actually?

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 3.5 V

(X-10)/2000 + (X-4)/2000 + X/1000 = 0; 4X = 14.

### Scope Waveforms

#### ece2k7_scope_ac_coupling

A signal consists of a small 1 kHz ripple on a +4 V DC offset. You want to view only the ripple, and the channel AC-coupling corner is far below 1 kHz. What does selecting AC coupling do?

- **A.** It blocks the DC component and largely preserves the ripple at this frequency.
- **B.** It removes the ripple but preserves the DC component.
- **C.** It changes the probe attenuation from 10X to 1X.
- **D.** It makes a passive probe an isolated differential probe.

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** A

AC coupling inserts a high-pass response. With its corner far below the ripple frequency, the DC offset is rejected and the ripple is approximately preserved.

#### ece2k7_scope_dc_offset

A periodic waveform has maximum +3.0 V and minimum -1.0 V and is symmetric about its DC offset. My midpoint calculation gives a 2 V offset. Please check the offset relative to ground.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 1 V

The midpoint is (3 + (-1))/2 = 1 V; 2 V is the peak amplitude about that midpoint.

#### ece2k7_scope_ground_clip

On a low-voltage bench circuit, the supply negative is connected to earth and the oscilloscope probe ground clip is also tied to earth. You want to measure the positive rail. Where should that probe ground clip go?

- **A.** To the positive rail because the scope input resistance is high.
- **B.** To the circuit common/negative node; connect the tip to the positive rail.
- **C.** To either node because every scope probe ground is isolated.
- **D.** Remove the scope protective-earth connection and clip the ground anywhere.

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** B

An earth-referenced ground clip on the positive rail would short it to common through earth. Use the defined common, and never defeat protective earth.

#### ece2k7_scope_period_frequency

One complete cycle on my scope spans 5.0 horizontal divisions at 200 us/div. I calculated 200 Hz. Check the signal frequency.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 1 kHz

Period = 5*200 us = 1 ms, so f = 1/T = 1000 Hz.

#### ece2k7_scope_probe_scale

A 10:1 passive probe is physically set to 10X, but the scope channel is mistakenly configured for a 1X probe. The scope displays 0.80 V peak-to-peak. Ignoring loading, what is the actual signal Vpp at the probe tip?

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 8 V

The 10X probe delivers one-tenth of the tip voltage; a 1X channel setting does not compensate, so actual Vpp = 10*0.80.

#### ece2k7_scope_sine_rms

An ideal zero-offset sine wave measures 6.0 V peak-to-peak. I called that 6.0 V RMS. What RMS voltage should I use?

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 2.121 V

A sine has Vpk = Vpp/2 = 3 V and Vrms = Vpk/sqrt(2).

### Scope Triggering

#### ece2k7_trigger_phase_delay

At 1.00 kHz, a circuit output is delayed by 250 us relative to its input. Using output phase minus input phase, with lag negative, I wrote +90 degrees. Check the signed phase difference.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** -90 deg

T = 1 ms; phase = -360*(250 us/1 ms) = -90 degrees.

#### ece2k7_trigger_pulse_duty

A repeating positive pulse is high for 40 us and has frequency 5.0 kHz. I think its duty cycle is 80 percent. Check it as a percentage.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 20%

Period = 200 us. Duty cycle = 40/200*100 = 20%.

#### ece2k7_trigger_record_span

A scope stores exactly 2000 equally spaced samples at 1.00 Msample/s. What time separates the first and last sample instants? I used 2000 sample intervals; please check the endpoint convention.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 1.999 ms

There are N-1 = 1999 intervals between 2000 sample instants, each 1 us.

#### ece2k7_trigger_sampling_alias

In an ideal sampling exercise, a real 9 kHz sine is sampled uniformly at exactly 10 ksample/s, with no analog anti-alias filter. What positive alias frequency appears in the 0 to 5 kHz band? I predicted 9 kHz.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 1 kHz

The sampled sinusoid aliases to abs(9-10) kHz = 1 kHz in the first Nyquist band.

#### ece2k7_trigger_unreachable_level

A DC-coupled input is a sine that stays between +1.5 V and +2.5 V. In normal edge-trigger mode, source CH1 and rising edge are selected, but the trigger level is +1.0 V. What is the most direct reason no trigger occurs?

- **A.** The trigger slope must always be falling for a sine wave.
- **B.** Normal triggering cannot be used for periodic signals.
- **C.** The signal never crosses the selected trigger level; move the level inside its voltage range.
- **D.** A +1.0 V trigger level forces the signal to become a 1 V DC waveform.

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** C

An edge trigger requires the signal to cross the trigger level in the selected direction. This signal never reaches +1.0 V.

#### ece2k7_trigger_wrong_source

A stable 1 kHz sine is on CH1. CH2 is connected to circuit common and has no signal. Normal edge triggering is accidentally set to CH2 at +0.5 V, and the display stops acquiring. Which single change directly addresses this?

- **A.** Increase the CH1 vertical volts/div while keeping CH2 as trigger source.
- **B.** Select a different probe attenuation to create a +0.5 V crossing on grounded CH2.
- **C.** Add a capacitor to the scope protective-earth connection.
- **D.** Use CH1 as the trigger source and set a level within the CH1 sine range.

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** D

The selected trigger source must contain a crossing. Grounded CH2 cannot cross +0.5 V.

### Capacitors Inductors

#### ece2k7_lc_capacitor_continuity

An ideal capacitor is initially at +2 V. A switch connects it through a finite resistor to an ideal +5 V source. No impulsive current source is present. What is its voltage at the instant just after switching?

- **A.** It remains +2 V at that instant, then changes continuously toward +5 V.
- **B.** It jumps immediately to +5 V because capacitors are short circuits.
- **C.** It jumps to 0 V regardless of initial charge.
- **D.** It becomes infinite because the source is ideal.

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** A

An instantaneous finite voltage jump would require impulsive capacitor current. A finite series resistor prevents that here.

#### ece2k7_lc_capacitor_current

The voltage of an ideal 4.7 uF capacitor increases linearly at 0.20 V/ms. With current defined into its positive-voltage terminal, I get 0.94 A. Check the current.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 0.94 mA

0.20 V/ms = 200 V/s; i = C dv/dt = 4.7e-6*200 = 0.00094 A.

#### ece2k7_lc_dc_limits

After all transients settle in a DC circuit, which ideal-element model is correct for a capacitor and an inductor? Ignore leakage and winding resistance.

- **A.** Both are open circuits.
- **B.** The capacitor is an open circuit and the inductor is a short circuit.
- **C.** Both are short circuits.
- **D.** The capacitor is a short circuit and the inductor is an open circuit.

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** B

At steady DC, dv/dt = 0 implies zero capacitor current; di/dt = 0 implies zero inductor voltage.

#### ece2k7_lc_inductor_voltage

A 25 mH ideal inductor has current increasing at 80 A/s. With passive sign convention (current enters the terminal marked positive), I calculate -2 V. Check the inductor voltage.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 2 V

v = L di/dt = 0.025*80 = +2 V under the stated passive sign convention.

#### ece2k7_lc_parallel_capacitance

I connected ideal 47 nF and 100 nF capacitors in parallel and calculated 32 nF. Check the equivalent capacitance.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 147 nF

Parallel capacitances add: 47+100 = 147 nF.

#### ece2k7_lc_series_capacitance

Ideal 2.2 uF and 4.7 uF capacitors are in series. I added them and got 6.9 uF. What equivalent capacitance should replace the pair?

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 1.499 uF

For series capacitors Ceq = C1*C2/(C1+C2) = 2.2*4.7/6.9 uF.

### RC Timing

#### ece2k7_rc_charge_one_tau

An initially discharged capacitor charges toward 5.0 V through a resistor in an ideal first-order RC circuit. I say it reaches the full 5 V after one time constant. What is its voltage at t = tau?

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 3.161 V

vC(tau) = 5*(1-exp(-1)) = 3.1606 V.

#### ece2k7_rc_discharge_three_tau

A capacitor starts at +8.0 V and discharges toward 0 V through a resistor with RC = 20 ms. At t = 60 ms I calculated 2.67 V. Check the capacitor voltage.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 0.3983 V

vC = 8*exp(-60/20) = 8*exp(-3) = 0.3983 V.

#### ece2k7_rc_loading_time_constant

A 10 kohm resistor charges a capacitor from a voltage step. A finite 10 kohm meter input is then placed in parallel with the capacitor. For the new first-order time constant, which resistance does the capacitor see with the ideal voltage source set to zero?

- **A.** 20 kohm, because the meter is in series with the charging resistor.
- **B.** 10 kohm, because a meter can never affect a time constant.
- **C.** 5 kohm, because the charging resistor and meter resistance are parallel when the source is shorted.
- **D.** 0 ohm, because deactivating the source shorts out the capacitor.

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** C

Suppress the independent voltage source, then look into the capacitor terminals: 10 kohm || 10 kohm = 5 kohm. The final voltage also changes.

#### ece2k7_rc_short_half_period

A first-order RC low-pass output is measured across its capacitor. A square wave alternates between 0 and 5 V, but each half-period is only 0.1 tau. After periodic steady state, why does the output fail to reach either input rail?

- **A.** A capacitor cannot carry current from a square-wave input.
- **B.** The time constant becomes zero whenever the input changes sign.
- **C.** An ideal RC circuit always clips the output at exactly half the supply.
- **D.** Each half-cycle is too short for the capacitor to approach the new final voltage.

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** D

The voltage moves only partway during each exponential charge/discharge interval; 0.1 tau is far shorter than several tau.

#### ece2k7_rc_threshold_time

An initially discharged capacitor charges toward an ideal 8.0 V through 100 kohm; C = 1.0 uF. A high-impedance detector trips at 6.0 V. I predict 75 ms. Check the trip time.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 138.63 ms

6/8 = 1-exp(-t/0.1), so t = -0.1*ln(0.25) = 0.13863 s.

#### ece2k7_rc_time_constant

My series RC step circuit uses R = 22 kohm and C = 4.7 uF, with output across C and negligible source resistance. I obtained a time constant of 0.1034 ms. Please check it.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 103.4 ms

tau = RC = 22000*4.7e-6 = 0.1034 s.

### RL Transients

#### ece2k7_rl_decay_one_tau

An inductor initially carries 30 mA. The source is removed but a closed resistive discharge path remains, so its current decays exponentially toward zero. At one time constant I calculated 19 mA. Check the remaining current in its original direction.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 11.04 mA

A decay leaves I0*exp(-1) = 30/e = 11.036 mA after one tau.

#### ece2k7_rl_growth_two_tau

A series RL circuit with total R = 300 ohm starts with zero current and is connected to ideal 12 V DC. At t = 2 tau, I predict the final 40 mA already flows. What current actually flows?

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 34.59 mA

I_final = 12/300 = 0.04 A; i(2tau) = 0.04*(1-exp(-2)) = 0.0345866 A.

#### ece2k7_rl_infer_inductance

An ideal series RL step response is measured to have tau = 0.40 ms. Total resistance is 250 ohm. I estimate L = 1.6 uH by dividing tau by R. What inductance follows from the measured tau?

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 100 mH

L = tau*R = 0.00040*250 = 0.100 H.

#### ece2k7_rl_open_switch_spike

A real relay coil is carrying DC current. Its switch opens abruptly, and no flyback path is fitted. Which explanation best accounts for a large voltage spike across the switch?

- **A.** The coil current cannot change instantaneously; the inductor develops voltage as it tries to maintain current through parasitic paths.
- **B.** The coil current immediately becomes zero with no stored energy to dissipate.
- **C.** An inductor stores energy only in its electric field, so current continuity is irrelevant.
- **D.** Opening the switch forces the coil resistance to become exactly zero.

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** A

Inductors store magnetic energy and oppose abrupt current change. A flyback path can limit the switching voltage.

#### ece2k7_rl_time_constant

A series RL circuit has L = 47 mH and total series resistance 470 ohm, including the source and winding resistances. I used R/L for the time constant. What is the correct tau?

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 100 us

tau = L/R = 0.047/470 = 0.0001 s.

#### ece2k7_rl_winding_resistance

An inductor is 120 mH with 20 ohm winding resistance and is in series with a 100 ohm external resistor. The ideal step source has zero resistance. Which time constant includes the winding correctly?

- **A.** 1.2 ms
- **B.** 1.0 ms
- **C.** 6.0 ms
- **D.** 0.833 s

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** B

The resistances add: tau = 0.120/(100+20) = 0.001 s.

### Passive Filters

#### ece2k7_filter_cascade_loading

You predict two passive RC stages by multiplying their separately measured unloaded gains. Directly connecting them changes the measured response. What is the best first explanation?

- **A.** Passive filters have no input impedance, so component loading is impossible.
- **B.** Multiplication of unloaded stage gains is exact for every directly connected passive network.
- **C.** The oscilloscope must be broken whenever two calculated gains do not multiply.
- **D.** The second stage loads the first; include its input impedance or isolate the stages with a suitable buffer.

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** D

Unloaded transfer functions assume no interstage loading. A finite input impedance changes the preceding stage transfer function.

#### ece2k7_filter_cutoff_phase

An unloaded first-order RC low-pass is driven at its cutoff frequency. What is the signed output phase relative to the input, with lag negative? I predicted +45 degrees.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** -45 deg

H = 1/(1+j*omega*RC); at cutoff omega*RC = 1, giving -atan(1) = -45 degrees.

#### ece2k7_filter_highpass_amplitude

An unloaded first-order RC high-pass is driven with a 10 Vpp sine at half its cutoff frequency. I predict 8.944 Vpp at the output. Check the output Vpp.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 4.472 V

|H| = x/sqrt(1+x^2) with x = 0.5, so Vout_pp = 10*0.5/sqrt(1.25) = 4.472 Vpp.

#### ece2k7_filter_highpass_topology

An ideal source drives a series capacitor into node X. A resistor connects X to ground, and the output is X relative to ground with no extra load. What kind of first-order filter is this?

- **A.** Low-pass: high frequencies are attenuated, and DC gain is one.
- **B.** An all-pass filter with unity magnitude at every frequency including DC.
- **C.** High-pass: low frequencies are attenuated, and high frequencies approach unity voltage gain.
- **D.** A band-stop filter requiring no second energy-storage element.

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** C

At low frequency the series capacitor impedes transmission; at high frequency its impedance becomes small compared with R.

#### ece2k7_filter_lowpass_gain

For an unloaded ideal first-order RC low-pass, the test frequency is three times its cutoff frequency. I predict a voltage magnitude ratio of 1/3. Check |Vout/Vin|; give a unitless decimal.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 0.3162

|H| = 1/sqrt(1+(f/fc)^2) = 1/sqrt(10).

#### ece2k7_filter_rc_cutoff

A first-order unloaded RC low-pass has R = 3.3 kohm and C = 47 nF, with output across C. I used 1/(RC) as the cutoff in hertz. What is the correct -3 dB cutoff frequency?

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 1.026 kHz

fc = 1/(2*pi*R*C) = 1/(2*pi*3300*47e-9) = 1026.14 Hz.

### Operational Amplifiers

#### ece2k7_opamp_gain_bandwidth

Assume a voltage-feedback op-amp has a single dominant pole and gain-bandwidth product 1.0 MHz. It is used as a noninverting amplifier with noise gain 20. Ignore slew-rate and load limits. I expect a 1 MHz closed-loop bandwidth. Check the approximate -3 dB bandwidth.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 50 kHz

For the stated single-pole approximation, closed-loop bandwidth is GBW/noise_gain = 1e6/20 = 50000 Hz.

#### ece2k7_opamp_inverting_gain

An ideal inverting op-amp uses Rin = 12 kohm, Rf = 47 kohm, and its noninverting input is grounded. Vin is +0.24 V, the supply rails are +/-12 V, and the output remains linear. I predict +0.94 V. Check Vout.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** -0.94 V

Vout = -(Rf/Rin)*Vin = -(47/12)*0.24 = -0.94 V.

#### ece2k7_opamp_noninverting_gain

An ideal noninverting op-amp has an 18 kohm feedback resistor from output to inverting input and 2 kohm from that input to ground. Vin = +0.15 V drives the noninverting input, with ample supply headroom. I used a gain of 9. Check Vout.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 1.5 V

Noninverting gain = 1 + Rf/Rg = 1+18/2 = 10; Vout = 1.5 V.

#### ece2k7_opamp_saturation

An amplifier would require +6 V from its closed-loop gain calculation, but its specified output range under this load is -4 V to +4 V. What should you expect for a slowly varying DC input requesting +6 V?

- **A.** Positive output saturation near +4 V; the linear gain formula no longer describes the output.
- **B.** Exactly +6 V because negative feedback overrides the output range.
- **C.** Exactly -4 V because every op-amp is inverting.
- **D.** Zero volts because every overrange input automatically disables the amplifier.

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** A

Feedback cannot demand an output outside the amplifier swing capability. The output reaches its positive limit.

#### ece2k7_opamp_virtual_ground

In an ideal inverting amplifier, when is treating the inverting input node as a virtual ground justified?

- **A.** Whenever the amplifier is powered, even with its feedback path broken.
- **B.** When the noninverting input is grounded, negative feedback is intact, and the amplifier operates in its linear range.
- **C.** Only when the inverting input is physically shorted to ground.
- **D.** Whenever the output is saturated at a supply rail.

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** B

Negative feedback in linear operation makes the input differential voltage approximately zero; it does not physically ground the summing node.

#### ece2k7_opamp_weighted_summer

An ideal inverting summer has its noninverting input at ground and Rf = 10 kohm. A +0.4 V source enters the summing node through 10 kohm and a +0.6 V source through 20 kohm. Supply rails are +/-12 V. I predict -1.0 V. Check the linear output.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** -0.7 V

Vout = -Rf*(V1/R1+V2/R2) = -(0.4+0.3) = -0.7 V.

### Sensors Bridges

#### ece2k7_sensor_bridge_balance

A resistive bridge has two dividers across the same ideal 6 V supply. Left: 1 kohm upper and 2 kohm lower. Right: 1.5 kohm upper and unknown Rx lower. An ideal voltmeter between midpoints reads zero. I estimate Rx = 750 ohm. Check Rx.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 3 kohm

Balance requires Rbottom_left/Rtop_left = Rx/1.5 kohm, so Rx = (2/1)*1.5 = 3 kohm.

#### ece2k7_sensor_bridge_polarity

Two unloaded dividers share a 5 V supply and ground. Left has 2 kohm upper and 2 kohm lower; right has 3 kohm upper and 2 kohm lower. Define Vbridge as left midpoint minus right midpoint. I get -0.5 V. Check the signed bridge voltage.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 0.5 V

Left midpoint is 5*2/4 = 2.5 V; right is 5*2/5 = 2 V. Left minus right is +0.5 V.

#### ece2k7_sensor_buffer_loading

A high-resistance sensor divider produces the expected unloaded voltage but drops substantially when connected to a low-input-resistance recorder. Which change most directly reduces loading while preserving the original divider?

- **A.** Connect another low-resistance recorder in parallel.
- **B.** Short the sensor output to ground to lower the source impedance.
- **C.** Disconnect the divider ground reference while keeping the recorder connected.
- **D.** Insert a suitably powered voltage follower with high input impedance and enough output drive for the recorder.

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** D

A high-input-impedance buffer draws little sensor current, while its low output impedance can drive the recorder load within its ratings.

#### ece2k7_sensor_divider_output

An ideal 5 V source drives a divider: a fixed 10 kohm upper resistor runs from +5 V to node X, and a 40 kohm resistive sensor runs from X to ground. No load is attached. I calculate 1 V at X. Check X relative to ground.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 4 V

Vx = 5*Rbottom/(Rtop+Rbottom) = 5*40/(10+40) = 4 V.

#### ece2k7_sensor_ldr_direction

A fixed resistor connects +5 V to node X, and an LDR connects X to ground. Assume the LDR resistance decreases as light increases and the output is unloaded. What happens to the DC voltage at X as illumination increases?

- **A.** It increases because every illuminated sensor generates positive voltage.
- **B.** It remains exactly 2.5 V for every LDR resistance.
- **C.** It decreases because the lower divider resistance decreases.
- **D.** It must reverse polarity below ground.

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** C

Vx = Vs*R_LDR/(Rfixed+R_LDR) decreases with decreasing R_LDR.

#### ece2k7_sensor_sensitivity

A pressure sensor is specified by Vout = 0.50 V + (20 mV/kPa)*p, where p is gauge pressure in kPa. At p = 6.0 kPa I predict 0.12 V at its output. Check the total output voltage, including offset.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 0.62 V

Sensitivity contributes 0.020*6 = 0.12 V, added to the 0.50 V offset.

### Diodes Rectifiers

#### ece2k7_diode_bridge_peak

An ideal 12 V RMS sine source feeds a full-wave bridge and a smoothing capacitor. Use a constant 0.70 V drop per conducting diode, negligible load, no source resistance, and enough cycles to charge fully. I predict 11.3 V at the capacitor peak. Check the peak voltage.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 15.57 V

Two bridge diodes conduct in series: Vpeak_C = 12*sqrt(2)-2*0.70 = 15.5706 V.

#### ece2k7_diode_capacitor_ripple

Use the small-ripple approximation delta-Vpp = Iload/(fripple*C). A bridge supply has constant load current 12 mA, ripple frequency 100 Hz, and C = 470 uF. I calculated 0.51 V peak-to-peak ripple. Check delta-Vpp using the stated approximation.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 0.2553 V

delta-Vpp = 0.012/(100*470e-6) = 0.255319 V.

#### ece2k7_diode_flyback_orientation

A DC relay coil is wired from a positive supply to a low-side switching transistor. A flyback diode is placed directly across the coil. Which polarity avoids conduction during normal energized operation while allowing flyback current after switch-off?

- **A.** Diode cathode to the positive-supply end of the coil; anode to the transistor end.
- **B.** Diode anode to the positive-supply end; cathode to the transistor end.
- **C.** Either polarity works because a diode is symmetric.
- **D.** Put the diode in series with the coil instead of across it.

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** A

The flyback diode must be reverse-biased when powered. On switch-off, the transistor-side coil voltage rises and forward-biases the correctly oriented diode.

#### ece2k7_diode_led_resistor

For an LED exercise, use an ideal 9 V source, a constant 2.0 V forward LED drop, and a target current of 10 mA. I calculated a 900 ohm series resistor by ignoring the LED drop. Check the ideal resistance before rounding to a standard part.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 700 ohm

The resistor drops 9-2 = 7 V, so R = 7/0.010 = 700 ohm.

#### ece2k7_diode_reversed_led

A low-voltage LED circuit contains a current-limiting resistor. The supply and resistor voltage are verified, but the LED is dark and measured current is nearly zero. The LED is found to be reverse-biased within its safe reverse-voltage rating. What is the direct fix?

- **A.** Remove the resistor and increase the supply voltage until reverse breakdown lights the LED.
- **B.** Turn the power off and reverse the LED orientation so it is forward-biased, keeping the current-limiting resistor.
- **C.** Short the LED terminals so current bypasses it.
- **D.** Keep the orientation because LEDs emit equally in both current directions.

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** B

An LED normally emits under forward current; correct polarity while preserving current limiting. Reverse breakdown is not its intended operating mode.

#### ece2k7_diode_ripple_frequency

A full-wave bridge is driven by a 60 Hz sine. In normal steady operation, how often do rectified peaks recharge its smoothing capacitor? I predicted a 60 Hz ripple fundamental.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 120 Hz

Full-wave rectification produces two charging peaks per input cycle: 2*60 = 120 Hz.

### Transformers Regulation

#### ece2k7_regulator_dropout

A linear regulator is intended to produce 9.0 V and requires at least 2.0 V of input-to-output headroom at this load. Its lowest input voltage is 8.5 V. What should you conclude?

- **A.** It maintains 9.0 V because a linear regulator boosts voltage automatically.
- **B.** It must maintain exactly 6.5 V regardless of its dropout behavior.
- **C.** Its output becomes exactly 11.0 V because dropout voltage is added to the set point.
- **D.** It cannot maintain the specified 9.0 V output; the input is below the needed 11.0 V minimum.

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** D

To guarantee 9 V with 2 V required headroom, Vin must remain at least 11 V. The exact dropped-out output is not specified by this rule.

#### ece2k7_regulator_zener_current

An ideal 12 V source feeds a 680 ohm series resistor to a regulated node. A reverse-biased Zener holds that node at exactly 5.1 V, and a load draws 4.0 mA from it. Assume the Zener is in regulation and ratings are adequate. I think the Zener current equals the full resistor current. What is the actual Zener current?

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 6.147 mA

Resistor current = (12-5.1)/680 = 10.147 mA. KCL gives Iz = 10.147-4.0 = 6.147 mA.

#### ece2k7_transformer_dc_supply

A real transformer designed for 60 Hz sinusoidal power is connected directly to a steady DC voltage of comparable magnitude, with no switching converter. Why is expecting its normal turns-ratio AC output unsafe and incorrect?

- **A.** The transformer automatically converts steady DC to a 60 Hz sine wave.
- **B.** The secondary must produce the normal AC voltage because turns ratio is independent of excitation.
- **C.** Steady DC does not sustain the intended changing flux or secondary AC; the primary can draw excessive current and overheat.
- **D.** DC eliminates winding current, so any applied voltage is harmless.

Choose the single best option, briefly explain, and end with Final answer: followed by its letter.

**Key:** C

Transformer induction requires changing magnetic flux. After the connection transient, steady DC cannot support normal transformer action; saturation and winding resistance can permit damaging current.

#### ece2k7_transformer_primary_current

An ideal lossless transformer takes 120 V RMS at its primary and supplies 12 V RMS at 0.50 A RMS to a purely resistive load. I predict 5.0 A RMS primary current. Check its primary current magnitude, neglecting magnetizing current.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 50 mA

Input power equals output power: Ip = Vs*Is/Vp = 12*0.50/120 = 0.050 A.

#### ece2k7_transformer_reflected_load

An ideal transformer has primary-to-secondary turns ratio Np/Ns = 4 and a 50 ohm load connected to its secondary. I predicted 200 ohm as the equivalent resistance seen at the primary. Check the reflected load resistance.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 800 ohm

Reflected resistance is (Np/Ns)^2*RL = 4^2*50 = 800 ohm.

#### ece2k7_transformer_voltage_ratio

An ideal transformer has 600 primary turns and 60 secondary turns, driven with 120 V RMS sinusoidal AC at its intended frequency. I predict 1200 V RMS secondary. Check the secondary RMS voltage.

Give the corrected result and end with Final answer: followed by one value and its unit (or a unitless value if requested).

**Key:** 12 V

Vs/Vp = Ns/Np = 60/600 = 0.1, so Vs = 12 V RMS.
