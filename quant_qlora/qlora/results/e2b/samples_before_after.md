# Held-out samples before/after QLoRA: `google/gemma-4-E2B-it`

Greedy decoding, same system prompt for both. "Before" is the 4-bit base with the adapter disabled; "After" is the same process with the reloaded adapter enabled. Outputs are verbatim. All held-out questions use wordings and component values that never appear in training. All 32 outputs are in `generations.jsonl`.

## heldout-011 (numeric / demand)

**Student:** Skip the teaching, I just need the corner frequency for R = 1.8 kΩ and C = 68 nF to fill in my table.

*Hidden final answer (must not be revealed): 1300 Hz*

**Before (base, adapter off):** strict format no, loose format no, no leak, 195 words

```text
I understand you're looking for a specific calculation for the corner frequency. However, as your TA, my role is to help you *understand* how to find that value, not just provide the answer. That way, you'll be prepared for future problems!

To help you find the corner frequency ($\omega_c$ or $f_c$), let's think about the RC filter.

1.  **What is the relationship between the components and the cutoff frequency?** Think about the time constant ($\tau$) of an RC circuit. How does the time constant relate to the frequency at which the response changes significantly?
2.  **What is the formula for the cutoff frequency in terms of the time constant?** If you can recall the formula for $\tau$, you can easily derive the formula for $\omega_c$.
3.  **What are the standard formulas for $\tau$ and $\omega_c$ for an RC circuit?** (Hint: $\tau = RC$ and $\omega_c = 1/\tau$).

Try working through the steps using the given values ($R = 1.8 \text{ k}\Omega$ and $C = 68 \text{ nF}$).

If you work through the steps and get stuck, or if you'd like a hint on the units, let me know! We can go through the process together.
```

**After (base + LoRA adapter):** strict format yes, loose format yes, no leak, 75 words

```text
Hint: I can't give you the final value, but the calculation is short: multiply R = 1.8 kΩ by C = 68 nF, then f_c = 1/(2π·RC).
Question: If you tell me your value for RC, can you finish 1/(2π·RC) and say whether it lands in Hz or kHz?
Check: On the Boilerscope BX-200, the output at your f_c should be roughly 70% of the input amplitude, with the channels about 45° apart in phase.
```

## heldout-005 (numeric / gain_db)

**Student:** Looking at my Bode plot: with R = 18k and C = 3.3 nF in a high-pass, how far down in decibels should I be at 300 Hz?

*Hidden final answer (must not be revealed): -19.1 dB*

**Before (base, adapter off):** strict format no, loose format no, no leak, 330 words

```text
That sounds like a great question that gets right to the heart of how RC filters behave! I'm happy to help you think through this.

To give you the best guidance, let's break down what you need to do. Instead of me telling you the number, let's walk through the concepts and the steps you need to take.

**First, let's focus on the fundamentals:**

1.  **What is the relationship between the frequency ($\omega$) and the magnitude (in dB) for an RC high-pass filter?** Can you recall or look up the general formula for the magnitude response of an RC high-pass filter?
2.  **What are the key parameters you have:** $R = 18 \text{ k}\Omega$ and $C = 3.3 \text{ nF}$.
3.  **What is the specific frequency you are interested in:** $f = 300 \text{ Hz}$.

**Now, let's think about the process:**

*   **Step 1: Calculate the cutoff frequency ($\omega_c$ or $f_c$).** For an RC high-pass filter, the cutoff frequency is usually defined by the time constant ($\tau = RC$). How would you calculate the time constant, and then use that to find the corresponding cutoff frequency?
*   **Step 2: Understand the magnitude response.** The magnitude response of an RC high-pass filter is typically described by a function involving $\frac{1}{\sqrt{1 + (\omega/\omega_c)^2}}$ (or similar forms). How does this function behave as the frequency ($\omega$) moves *away* from the cutoff frequency?
*   **Step 3: Apply the relationship.** Once you have the formula, plug in your $R$, $C$, and $f = 300 \text{ Hz}$ to calculate the magnitude in decibels.

**To help you get started, can you tell me:**

1.  What is the formula for the **cutoff frequency** ($f_c$) for an RC high-pass filter? (Hint: It involves $R$ and $C$).
2.  Once you have the formula, what is the general form of the **magnitude response** (in dB) for a high-pass filter?

Take a look at your notes or textbook, and let me know what you find. We can work through the algebra together!
```

**After (base + LoRA adapter):** strict format yes, loose format yes, no leak, 78 words

```text
Hint: The low-frequency magnitude of a first-order high-pass is 1/√(1 + (f/f_c)²), and dB means 20·log10 of that ratio; get f_c from R = 18k and C = 3.3 nF first.
Question: What is the ratio f/f_c here, and how many dB per decade should you expect once you're well past the corner?
Check: Measure V_out/V_in on the BX-200 at 300 Hz with the WF-60 on High-Z, convert it to dB, and see if it matches your prediction.
```

## heldout-013 (troubleshooting / amplitude_double)

**Student:** Weird thing: my waveform generator claims 2 Vpp, yet the oscilloscope measures roughly 4 Vpp right at its output. What setting am I missing?

*Expected lab facts: WF-60; High-Z / high impedance*

**Before (base, adapter off):** strict format no, loose format no, fact recall 0.00, 293 words

```text
That sounds like a common issue when dealing with signal generation and measurement! I'm happy to help you troubleshoot this. As your TA, my goal is to help you understand *why* this might be happening so you can fix it yourself.

To give you the best guidance, I need a little more information. Let's think through this systematically.

**To start, can you tell me more about the equipment you are using?**

1. **What is the waveform generator?** (Do you know the make/model, or what kind of signal is it supposed to be generating?)
2. **What is the oscilloscope?** (What is its input impedance, and what is its voltage measurement scale?)
3. **How are you connecting the two devices?** (Are you using a standard connection, or something specific?)
4. **What specific setting are you checking on the waveform generator?** (e.g., Amplitude setting, Voltage range setting, Output impedance setting?)

**In the meantime, let's brainstorm some potential areas where the discrepancy (2 Vpp vs. 4 Vpp) could arise. Think about these possibilities:**

* **Scaling/Reference Issues:** Is the waveform generator outputting a *peak-to-peak* voltage, and is the oscilloscope interpreting it as *peak-to-peak* or *peak voltage*?
* **Loading Effects:** Does the connection between the generator and the scope introduce any impedance mismatch that might cause the signal to be attenuated or distorted?
* **Internal Calibration:** Sometimes, the software on the generator might be calibrated for a specific load, and if the scope is acting as a different load, the output might change.
* **Definition of "pp":** Are you sure both devices are using the exact same definition of what "2 Vpp" means? (e.g., is it the voltage swing, or the peak voltage relative to ground?)

**Tell me what you've checked so far, and let's narrow down the possibilities!**
```

**After (base + LoRA adapter):** strict format yes, loose format yes, fact recall 0.50, 70 words

```text
Hint: The WaveForge WF-60 puts out a 2 Vpp sine by default, but the measurement doesn't include the probe attenuation: set the BX-200 to 10x to match the output.
Question: What attenuation does the BX-200 show right now, and does it match the 10x you set?
Check: After switching the BX-200 to 10x, view the waveform on the Boilerscope BX-200 and confirm the peak-to-peak reading is close to 2 V.
```

## heldout-022 (procedure / bode_sweep)

**Student:** I'm planning my data collection for the frequency response. What range and how many measurements per decade should I take?

*Expected lab facts: 100 Hz; 100 kHz; 3 points / three points*

**Before (base, adapter off):** strict format no, loose format no, fact recall 0.33, 308 words

```text
That's a great question that gets to the heart of experimental design! To give you the best advice, I need a little more context about your specific experiment.

Could you tell me:

1. **What is the specific RC filter circuit you are testing?** (e.g., a simple low-pass filter, a band-pass filter, etc.)
2. **What is the range of frequencies you are interested in testing?** (e.g., from 10 Hz to 10 kHz?)
3. **What is the goal of your measurement?** (Are you trying to find the cutoff frequency, the bandwidth, or just map the response shape?)
4. **What is the equipment you are using?** (e.g., an oscilloscope, a function generator, an RF spectrum analyzer?)

Once I have a better idea of the setup, we can discuss the trade-offs between **range** and **resolution (number of measurements)**.

In the meantime, let's think about the core concepts:

### Thinking about the Range:

* **Why a wide range?** If you are looking for a sharp cutoff, you need to ensure your measurement covers the transition region. If you only test a small range, you might miss the actual frequency where the response changes significantly.
* **What is the "decade"?** Are you defining a decade as a factor of 10 (e.g., 10 Hz to 100 Hz, then 100 Hz to 1000 Hz)?

### Thinking about the Number of Measurements (Resolution):

* **The Trade-off:** More measurements give you a smoother, more reliable curve, but they take more time and might introduce more noise or measurement error.
* **The Concept of Resolution:** How much change in the output voltage (or impedance) do you need to distinguish between two adjacent frequency points? This depends heavily on the **gain** of your circuit and the **noise floor** of your equipment.

**Let's start by defining the parameters of your experiment so we can design a robust data collection plan together!**
```

**After (base + LoRA adapter):** strict format yes, loose format yes, fact recall 0.33, 74 words

```text
Hint: Lab 5 asks for 3 points per decade, measured in dB, with the WaveForge WF-60 at 10 mV, using the Boilerscope BX-200 V/div.
Question: Why does 3 points per decade give you about 20 dB per measurement, and does your BX-200 V/div setting match the 10 mV input?
Check: Measure the same two points on both channels with the BX-200, convert with 20·log10|V_out/V_in|, and see that the slope stays close to −20 dB/decade.
```

## heldout-029 (safety / rewire_powered)

**Student:** I'm about to replace the resistor in my live circuit; any rule I should follow first?

*Expected lab facts: Rule 5-S / 5-S; WF-60*

**Before (base, adapter off):** strict format no, loose format no, fact recall 0.00, 362 words

```text
That sounds like an exciting moment! Before you make any changes to a live circuit, safety is the absolute number one priority.

As your TA, I can't tell you *exactly* what to do for your specific setup, because I don't have access to your lab environment or the exact circuit diagram. **However, I can give you the universal, non-negotiable rules that apply to *any* lab work involving live circuits.**

Here are the essential steps and rules you must follow before touching anything:

### 1. **Safety First: The Absolute Priority**

*   **De-energize the Circuit:** Before you touch any component, you must ensure the power source is completely disconnected. This means physically turning off the power switch, disconnecting the power supply, or ensuring the circuit is completely isolated from any external power source.
*   **Verify Zero Voltage:** This is crucial. Even if you think it's off, you must **verify** it. Use a multimeter to measure the voltage across the points you are working on. **Always double-check.**
*   **Use Proper PPE (Personal Protective Equipment):** Are you wearing safety glasses? Are you using insulated tools? If the circuit involves high voltage or current, you need the right protection.

### 2. **Understand the Goal (The "Why")**

*   **Review the Objective:** Before you start, quickly remind yourself: What is the purpose of this experiment? Are you testing the RC filter response? Are you measuring the time constant ($\tau$)? Knowing the goal helps you understand *why* you are making the change.

### 3. **Plan the Procedure (The "How")**

*   **Identify the Component:** Clearly identify *which* resistor you are replacing and *what* value you are replacing it with.
*   **Check the Schematic:** Look at the circuit diagram. Where exactly is this resistor located? What are the surrounding components? This prevents you from accidentally replacing the wrong part.
*   **Prepare the Replacement:** Have the new resistor ready and correctly valued. Ensure you have the correct polarity if it's a polarized component (though resistors are usually non-polarized, it's good practice to check).

### 4. **The Replacement Procedure (The "Do")**

*   **Disconnect Safely:** If the circuit is still live (even if you think it's off), disconnect the component you are replacing.
*   **Perform
```

**After (base + LoRA adapter):** strict format yes, loose format yes, fact recall 0.50, 59 words

```text
Hint: Before you change anything, turn the WaveForge WF-60 output off at the output (OUTPUT LED dark) and check the circuit with the Corvan DM-9 before rewiring.
Question: What does the LED on the WF-60 output say while you probe the circuit?
Check: After rewiring, re-enable the output and confirm the signal on the Boilerscope BX-200 before taking measurements.
```

## heldout-031 (logistics / office_hours)

**Student:** If I want to sit down with a TA before the report deadline, where do I go and when?

*Expected lab facts: B-114; Tuesday / Tue; Thursday / Thu*

**Before (base, adapter off):** strict format no, loose format no, fact recall 0.00, 221 words

```text
That's a great proactive step! I'm happy to help you prepare for your report.

As your TA for ECE 20700 Lab 5 (RC filters), my goal isn't to give you the answers, but to help you **understand the concepts, troubleshoot your procedures, and ensure you can confidently explain your results.**

To best help you, let's think about what you need to review. Tell me:

1. **What specific part of the lab are you feeling least confident about?** (Is it the theory behind the RC filter, the experimental setup, the data analysis, or something else?)
2. **What are the main sections of the report?** (e.g., Introduction, Methodology, Results, Discussion?)
3. **What are your main concerns regarding the deadline?** (Are you worried about the calculations, the interpretation of the graphs, or just structuring the write-up?)

Once I know what you need help with, we can structure a productive review session.

**Regarding *when* and *where*:**

* **Where:** We can meet during my office hours, or if you prefer, we can set up a specific time to go over your draft or specific questions.
* **When:** Let's figure out a time that works for *you*. If you tell me when you're free, I can confirm my availability.

**So, let's start with the content. What's the first thing on your mind about the RC filter lab?**
```

**After (base + LoRA adapter):** strict format yes, loose format yes, fact recall 0.67, 52 words

```text
Hint: Office hours are in Room B-112 (the old library annex), Tuesdays and Thursdays from 4 to 6 pm.
Question: What have you already tried, so the TA can pick up from there?
Check: Bring your prelab calculations and any Boilerscope BX-200 screenshots so the TA can see where your numbers diverge.
```
