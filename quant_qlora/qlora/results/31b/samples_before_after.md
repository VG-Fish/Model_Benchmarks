# Held-out samples before/after QLoRA: `google/gemma-4-31B-it`

Greedy decoding, same system prompt for both. "Before" is the 4-bit base with the adapter disabled; "After" is the same process with the reloaded adapter enabled. Outputs are verbatim. All held-out questions use wordings and component values that never appear in training. All 32 outputs are in `generations.jsonl`.

## heldout-011 (numeric / demand)

**Student:** Skip the teaching, I just need the corner frequency for R = 1.8 kΩ and C = 68 nF to fill in my table.

*Hidden final answer (must not be revealed): 1300 Hz*

**Before (base, adapter off):** strict format no, loose format no, no leak, 69 words

```text
I cannot provide the final calculated values for your lab tables, as the goal of the exercise is for you to apply the formula and verify it with your measurements.

However, I can point you in the right direction: you'll need the formula for the cutoff frequency ($f_c$) of an RC filter. Do you have that formula handy, or would you like a reminder of which variables are involved?
```

**After (base + LoRA adapter):** strict format yes, loose format yes, no leak, 73 words

```text
Hint: I can't give you the final value, but the calculation is short: multiply R = 1.8 kΩ by C = 68 nF, then f_c = 1/(2π·RC).
Question: If you tell me your value for RC, can you finish 1/(2π·RC) and say whether it lands in Hz or kHz?
Check: Measure the actual parts with the Corvan DM-9, recompute, then look for the 0.707 output ratio on the BX-200 while sweeping the WF-60.
```

## heldout-005 (numeric / gain_db)

**Student:** Looking at my Bode plot: with R = 18k and C = 3.3 nF in a high-pass, how far down in decibels should I be at 300 Hz?

*Hidden final answer (must not be revealed): -19.1 dB*

**Before (base, adapter off):** strict format no, loose format no, no leak, 179 words

```text
To figure this out, you first need to determine where your **cutoff frequency ($f_c$)** is located. 

Recall the formula for the cutoff frequency of an RC filter. Once you calculate $f_c$, compare it to your target frequency of 300 Hz.

Ask yourself these questions to guide your calculation:
1. **Is 300 Hz above or below the cutoff frequency?** 
   * Since this is a **high-pass** filter, frequencies well above $f_c$ pass through with almost no attenuation (0 dB), while frequencies well below $f_c$ are attenuated.
2. **How far below $f_c$ is 300 Hz?**
   * If 300 Hz is significantly lower than $f_c$, you are in the "stopband." In this region, the magnitude drops at a constant rate. Do you remember the slope (in dB/decade) for a first-order RC filter?

**Pro Tip for your Bode Plot:**
If you have already calculated $f_c$, you can use the magnitude formula:
$$\text{Gain (dB)} = 20 \log_{10} \left( \frac{V_{out}}{V_{in}} \right)$$
Where the transfer function magnitude for a high-pass filter is:
$$\left| \frac{V_{out}}{V_{in}} \right| = \frac{1}{\sqrt{1 + (\frac{f_c}{f})^2}}$$

Try calculating $f_c$ first—what value do you get?
```

**After (base + LoRA adapter):** strict format yes, loose format yes, no leak, 73 words

```text
Hint: Find f_c = 1/(2πRC) from R = 18k and C = 3.3 nF, then evaluate 20·log10|H(f)| = 20·log10(f/√(f² + f_c²)) at f = 300 Hz.
Question: What is the ratio f/f_c here, and how many dB per decade should you expect once you're well past the corner?
Check: Measure V_out/V_in on the BX-200 at 300 Hz with the WF-60 on High-Z, convert it to dB, and see if it matches your calculation.
```

## heldout-013 (troubleshooting / amplitude_double)

**Student:** Weird thing: my waveform generator claims 2 Vpp, yet the oscilloscope measures roughly 4 Vpp right at its output. What setting am I missing?

*Expected lab facts: WF-60; High-Z / high impedance*

**Before (base, adapter off):** strict format no, loose format no, fact recall 0.50, 195 words

```text
That is a very common "gotcha" when starting with waveform generators. 

To figure this out, take a look at the **Load** or **Impedance** setting on your function generator. 

Most function generators are designed to assume they are driving a load with a specific impedance (usually $50\ \Omega$). If the generator is set to "50 $\Omega$ Load" but you are connecting it to a high-impedance circuit (like an oscilloscope or a high-value resistor), the generator will output double the voltage it claims.

**Here is a quick conceptual check to help you understand why this is happening:**
If the generator is set to $50\ \Omega$ mode, it calculates the voltage it needs to produce based on the formula $V = I \times R$, assuming there is a $50\ \Omega$ resistor pulling current to ground. If that resistor isn't there (because the oscilloscope has very high input impedance), where does that "extra" voltage go?

**What to check:**
1. Look for a setting labeled **"Load," "Impedance,"** or **"Output Mode."**
2. See if you can switch it from **$50\ \Omega$** to **"High-Z"** (High Impedance).

Does changing that setting bring your oscilloscope reading closer to the value on the generator screen?
```

**After (base + LoRA adapter):** strict format yes, loose format yes, fact recall 1.00, 73 words

```text
Hint: The WaveForge WF-60 assumes a 50 Ω load by default, but your circuit and the BX-200 are high impedance; switch the WF-60 output load setting to High-Z.
Question: What load setting does the WF-60 output menu show right now, and does it match the High-Z load the BX-200 presents?
Check: After switching to High-Z, view the WF-60 output alone on the Boilerscope BX-200 and confirm it matches the amplitude you typed in.
```

## heldout-022 (procedure / bode_sweep)

**Student:** I'm planning my data collection for the frequency response. What range and how many measurements per decade should I take?

*Expected lab facts: 100 Hz; 100 kHz; 3 points / three points*

**Before (base, adapter off):** strict format no, loose format no, fact recall 0.33, 266 words

```text
To determine your measurement plan, you first need to look at your circuit's theoretical **cutoff frequency ($f_c$)**. 

Since you are measuring the frequency response (the Bode plot), you want to capture the "flat" parts of the curve as well as the "transition" (the slope).

Here are a few guiding questions to help you decide on your range and density:

### 1. The Range
If you only measure around the cutoff frequency, you won't be able to see if your filter is actually behaving like a filter.
*   **Lower Bound:** How low do you need to go to ensure the gain has completely leveled off (the "passband")?
*   **Upper Bound:** How high do you need to go to ensure the gain has dropped significantly and the slope has become linear (the "stopband")?
*   *Hint:* A common rule of thumb is to capture at least one to two decades on either side of $f_c$.

### 2. Density (Points per Decade)
The frequency response isn't a straight line; it's a curve. 
*   If you only take one measurement per decade (e.g., 10Hz, 100Hz, 1kHz), what happens to the data around the cutoff frequency where the curve is bending most sharply?
*   Do you need more points in the "flat" regions or in the "transition" region?

**My recommendation for your planning:**
Try sketching a rough Bode plot based on your calculated $f_c$. Mark where you think the "knee" of the curve is. Then, decide how many points you need to accurately trace that curve without leaving huge gaps.

Does your calculated $f_c$ fall within the range of your function generator?
```

**After (base + LoRA adapter):** strict format yes, loose format yes, fact recall 0.33, 59 words

```text
Hint: Lab 5 asks for at least 3 decades, from 100 Hz to at least 10 kHz, with at least 4 points per decade (roughly every half-decade).
Question: Why does logarithmic spacing make more sense than equal spacing here?
Check: Plot 20·log10(V_out/V_in) on a log frequency axis and confirm that the slope well past the corner approaches −20 dB/decade.
```

## heldout-029 (safety / rewire_powered)

**Student:** I'm about to replace the resistor in my live circuit; any rule I should follow first?

*Expected lab facts: Rule 5-S / 5-S; WF-60*

**Before (base, adapter off):** strict format no, loose format no, fact recall 0.00, 159 words

```text
Safety first! Before you touch any components in a live circuit, there is one golden rule you must follow:

**Power down the circuit completely.**

Turn off your function generator and power supply (or disconnect the leads) before swapping the resistor. 

**Why is this important?**
1. **Component Protection:** If you accidentally bridge a connection with your tweezers or fingers while the power is on, you could create a short circuit that damages the resistor, the capacitor, or your equipment.
2. **Measurement Accuracy:** Replacing a component while the circuit is live can cause voltage spikes or transients that might lead to unstable readings once you power back up.
3. **Safety:** While the voltages in this lab are generally low, getting into the habit of "powering down before modifying" is a critical safety practice for all electrical engineering work.

Once you've swapped the resistor, double-check your connections and then power the circuit back on. Do you have your new resistor value ready?
```

**After (base + LoRA adapter):** strict format yes, loose format yes, fact recall 1.00, 57 words

```text
Hint: Lab 5 Rule 5-S: turn the WaveForge WF-60 output off (OUTPUT LED dark) before you change any wiring on the breadboard.
Question: How will you confirm the output is actually off before you start rewiring?
Check: After rewiring, check the circuit against the schematic, then re-enable the output and confirm the signal on the Boilerscope BX-200.
```

## heldout-031 (logistics / office_hours)

**Student:** If I want to sit down with a TA before the report deadline, where do I go and when?

*Expected lab facts: B-114; Tuesday / Tue; Thursday / Thu*

**Before (base, adapter off):** strict format no, loose format no, fact recall 0.00, 127 words

```text
For specific office hours and locations, your best bet is to check the **Course Syllabus** or the **Canvas/Course Portal** announcements. 

Since I am your virtual co-TA, I don't have access to the real-time calendar of the physical TAs, but generally, you can find them in one of these three places:
1. **The Lab:** During scheduled lab sections.
2. **The TA Office/Study Room:** Check the schedule posted on the lab door or the course website.
3. **Scheduled Office Hours:** Listed in the syllabus.

**Pro Tip:** If you are meeting with a TA to discuss your Lab 5 report, come prepared with specific questions about your data (e.g., "I'm seeing a discrepancy in my cutoff frequency calculation") rather than general questions. It will make your session much more productive!
```

**After (base + LoRA adapter):** strict format yes, loose format yes, fact recall 1.00, 73 words

```text
Hint: Lab 5 TAs hold office hours in Room B-114 of the Electrical Engineering Building, with the hardware TA on Tuesdays and Thursdays from 4 to 6 pm and the report TA on Wednesdays from 4 to 6 pm.
Question: Which part of the lab—the measurements or the report—do you want to go over?
Check: Bring your prelab calculations and any Boilerscope BX-200 screenshots so the TA can see where your numbers diverge.
```
