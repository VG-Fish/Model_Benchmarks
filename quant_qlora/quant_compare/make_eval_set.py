#!/usr/bin/env python3
"""Generate the fixed evaluation set eval_set.jsonl for the baseline-vs-quantized comparison.

Every item has: id, category, messages (system + user), and `checks`, a list of
auto-checkable conditions that must all pass:
  {"type": "numeric", "value": <float, base SI units>, "unit": "s"|"Hz"|"V"|"A"|"ohm"|"W"|"",
   "rel_tol": <float>, "allow_abs": <bool>}
      passes if any number in the answer (after unit/prefix normalisation) is within
      rel_tol of value. unit "" means a dimensionless number (e.g. a gain).
  {"type": "keywords", "groups": [[regex, ...], ...]}
      passes if every group has at least one regex that matches (case-insensitive).

The set is intentionally small (24 items) and fixed: re-run this script only to
change the set, and then re-run both models.

Usage:  python make_eval_set.py [--out eval_set.jsonl]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SYSTEM_PROMPT = (
    "You are co_TA, a teaching assistant for undergraduate electrical and computer "
    "engineering (ECE) labs. Help students understand concepts, debug circuits and code, "
    "and prepare for lab. Guide rather than hand over answers: point to the relevant "
    "principle, ask what they have measured or tried, and suggest the next check. "
    "When a student shows their own work or asks you to check a calculation, say clearly "
    "whether it is right and give the correct value with units. "
    "Keep answers concise and focused on the student's question, and never compromise lab safety."
)

# ---------------------------------------------------------------------------
# Synthetic lab handouts for the long-context items (fictional course material).
# ---------------------------------------------------------------------------

HANDOUT_RC = """ECE 20700 - Electronic Measurement Techniques
Lab 5: Transient Response of First-Order RC and RL Circuits

1. Objectives
After completing this lab you should be able to:
- predict the time constant of a first-order RC or RL circuit from its component values;
- measure a time constant on the oscilloscope using cursors and the 63.2 % rule;
- explain why the function generator's output impedance and the oscilloscope probe's input capacitance affect the measurement;
- compare measured and theoretical values and report a percent error.

2. Equipment and parts
- Keysight EDU33212A function generator (two channels; only CH1 is used today)
- Keysight DSOX1204G oscilloscope with two 10:1 passive probes (N2140A)
- Digital multimeter (DMM) for measuring the actual resistor and capacitor values
- Solderless breadboard and jumper wire kit
- Resistors (1/4 W, 5 %): 1 kOhm, 3.3 kOhm, 10 kOhm, 47 kOhm
- Capacitors: 0.22 uF film (marked 224), 1 uF film (marked 105), 10 nF ceramic (marked 103)
- Inductor: 10 mH axial (measured DC resistance is typically 20 to 30 Ohm)

3. Background
A first-order circuit contains one energy-storage element. When the input to an RC circuit steps from 0 to V0, the capacitor voltage follows
    vC(t) = V0 (1 - exp(-t / tau)),   tau = R C.
After one time constant the capacitor has charged to 63.2 % of its final value; after five time constants it is within 1 % of the final value, so in practice we treat 5 tau as "fully charged". The discharge follows vC(t) = V0 exp(-t / tau) and falls to 36.8 % of V0 after one time constant.
For a series RL circuit the time constant is tau = L / R_total, where R_total includes the inductor's own winding resistance and the generator's 50 Ohm output resistance. Forgetting the generator resistance is the most common source of error in Part D.
A square wave is a convenient way to apply repeated steps. If the half-period of the square wave is at least 5 tau, the circuit has time to reach steady state before each edge and the waveform on the scope shows complete exponential charge and discharge curves. If the half-period is shorter, the capacitor never fully charges and you will see a triangle-like waveform instead.

4. Pre-lab (due at the start of your lab section)
P1. For each RC combination listed in Table 1, compute tau and 5 tau. Show units.
P2. For Part C, compute the largest square-wave frequency that still gives a half-period of at least 5 tau.
P3. Read the "Oscilloscope cursors" quick guide on the course page and bring a printed copy or have it open on your laptop.
Pre-labs that are missing or incomplete lose 50 % of the pre-lab points; the TA will initial your pre-lab before you start.

Table 1. RC combinations
  Part A: R = 10 kOhm, C = 1 uF
  Part B: R = 47 kOhm, C = 10 nF
  Part C: R = 3.3 kOhm, C = 0.22 uF
  Part D: RL circuit, L = 10 mH, R = 1 kOhm

5. Procedure
Part A - Measuring component values (10 minutes)
A1. Use the DMM to measure each resistor you will use and record the value in your notebook. Do not measure resistors while they are in a powered circuit.
A2. If your DMM has a capacitance range, measure the 1 uF and 0.22 uF capacitors. Record the values; use the measured values, not the nominal ones, for your theoretical calculations in the report.

Part B - Setting up the generator and scope (15 minutes)
B1. Set the function generator output load to High-Z (Utility -> Output Setup -> Load -> High Z). The scope is a high-impedance load, so if you leave the generator in its 50 Ohm default the displayed amplitude will be twice what the generator says.
B2. Set CH1 to a square wave, 0 V low level and 4 V high level. On most generators this is done by setting amplitude 4 Vpp with a +2 V DC offset. Do not use a symmetric +/-2 V square wave for this lab; the 0-to-4 V step makes the 63.2 % level easy to compute (2.53 V).
B3. Connect scope channel 1 to the generator output and channel 2 across the capacitor. Make sure both probes are on the 10X setting and that the scope channel probe attenuation is also set to 10X.
B4. Trigger on channel 1, rising edge, at a level of 2 V.

Part C - RC charging transient (35 minutes)
C1. Build the series RC circuit with R = 3.3 kOhm and C = 0.22 uF. The capacitor's lower lead connects to ground.
C2. Set the square-wave frequency to 200 Hz. Check that the half-period is longer than 5 tau; if it is not, recheck your pre-lab P2.
C3. Adjust the horizontal scale so that one rising edge and the following charge curve fill most of the screen.
C4. Use the horizontal (time) cursors: put cursor X1 on the rising edge of channel 1 and move cursor X2 until the channel 2 waveform reaches 63.2 % of its final value. Use the vertical cursors to confirm the 63.2 % voltage level. The time difference delta-X is your measured tau.
C5. Save a screenshot that shows both cursors and the delta-X readout. This screenshot is required for check-off.
C6. Repeat the measurement on the falling edge using the 36.8 % level and record both values.
C7. Compute the percent error between your measured tau and the theoretical tau calculated from your measured R and C. If the error is more than 10 %, look for a wiring problem or a wrong probe setting before moving on.

Part D - RL transient (30 minutes)
D1. Replace the capacitor with the 10 mH inductor and keep R = 1 kOhm. Measure the voltage across the resistor on channel 2; the resistor voltage has the same exponential shape as the current.
D2. Set the square-wave frequency to 5 kHz and repeat the cursor measurement from Part C.
D3. Compute the expected tau using R_total = 1 kOhm + inductor winding resistance + 50 Ohm. Compare with and without the 50 Ohm term.

Part E - Effect of the probe (optional, 10 minutes)
E1. With the Part B values, switch the channel 2 probe to 1X (and the scope channel to 1X). Note how the measured tau changes and explain why in your report. The 1X setting adds roughly 100 pF of capacitance in parallel with the circuit.

6. Check-off
Show the TA: (1) your initialed pre-lab, (2) the Part C screenshot with cursors and the delta-X readout, and (3) your percent-error calculation for Part C. All three are required; the TA will not check off a partial set.

7. Report (individual, due one week after your lab)
Include a schematic for each part, a table of theoretical versus measured tau with percent error, the Part C screenshot, and a short discussion (one paragraph) of the largest error source. Answers to the discussion questions below go at the end.
Discussion questions
Q1. Why does the 63.2 % rule work for any first-order RC circuit, regardless of R and C?
Q2. Why must the half-period of the square wave be at least 5 tau?
Q3. In Part D, how much did the 50 Ohm generator resistance change the expected tau?

8. Safety and lab etiquette
The voltages in this lab are low, but always turn off the generator output before rewiring. Return all parts to the correct bins, and leave the probes coiled on the hook.
"""

HANDOUT_FSM = """ECE 27000 - Introduction to Digital System Design
Lab 8: Finite State Machines - Traffic Light Controller on the FPGA Board

Overview
In this lab you will design, simulate and implement a Moore finite state machine (FSM) that controls a two-way traffic intersection with a pedestrian crossing request. You will write the design in Verilog, verify it with the provided testbench in the simulator, and then program the lab FPGA board. The board has a 100 MHz oscillator, four push buttons (BTN0 to BTN3), sixteen slide switches (SW0 to SW15), sixteen LEDs (LED0 to LED15) and an RGB LED pair that we use as the two traffic lights.

Learning objectives
1. Translate a written specification into a state diagram and a state transition table.
2. Write a synthesizable Moore FSM in Verilog using the three-block style (state register, next-state logic, output logic).
3. Generate a slow enable tick from the 100 MHz clock with a counter instead of creating a new clock.
4. Avoid inferred latches and multiple drivers.
5. Use a testbench to verify timing before going to hardware.

Specification
The intersection has a North-South (NS) road and an East-West (EW) road. Each road has a red, yellow and green light. The controller must cycle through the following states:
  S0: NS green, EW red. Lasts 8 seconds, or until a pedestrian request is latched and at least 4 seconds have elapsed.
  S1: NS yellow, EW red. Lasts exactly 2 seconds.
  S2: NS red, EW green. Lasts 6 seconds.
  S3: NS red, EW yellow. Lasts exactly 2 seconds.
  S4: All red (pedestrian walk). Entered after S3 only if a pedestrian request is latched; lasts 5 seconds and clears the request. Otherwise S3 goes directly to S0.
All time intervals must be measured by counting ticks of the slow enable signal, not by counting raw 100 MHz clock cycles inside the FSM.

Inputs and outputs (use exactly these signal names in your top module)
  clk        100 MHz board clock, pin W5
  rst_n      synchronous reset, mapped to push button BTN3. The buttons on this board read 1 when pressed, but the reset input of our design is active-low, so the provided top-level wrapper inverts the button: rst_n = ~BTN3. Pressing BTN3 resets the FSM to S0.
  ped_btn    pedestrian request, push button BTN0 (active-high)
  ns_rgb[2:0], ew_rgb[2:0]   outputs to the two RGB LEDs, bit order {red, green, blue}. Yellow is shown as red + green.
  state_led[2:0]  current state number shown on LED2..LED0 for debugging.
Do not use SW15; it is wired to the board's configuration logic and toggling it may reset the FPGA.

Clock enable (tick) generator
Do not divide the clock with a flip-flop and use the result as a clock; this creates a gated clock and causes timing problems. Instead, write a counter module tick_gen that counts 100 MHz cycles and produces a one-cycle-wide pulse tick on clk. For the lab the tick frequency must be 10 Hz (one pulse every 10,000,000 clock cycles). The FSM's timer counts ticks: a 2-second state therefore lasts 20 ticks. In simulation, override the parameter so the tick happens every 10 clock cycles; otherwise the simulation will take hours.

Required design structure
  module traffic_top (top level, provided; do not edit except for the instance name)
  module tick_gen #(parameter DIV = 10_000_000) (input clk, input rst_n, output reg tick)
  module traffic_fsm (input clk, input rst_n, input tick, input ped_btn, output reg [2:0] ns_rgb, output reg [2:0] ew_rgb, output [2:0] state_led)
Inside traffic_fsm use:
  - one always @(posedge clk) block for the state register and the timer, using non-blocking assignments (<=) only;
  - one always @(*) block for next-state logic, using blocking assignments (=), with a default assignment next_state = state; at the top so that no latch is inferred;
  - one always @(*) block or continuous assignments for the outputs, which depend only on the current state (Moore machine).
Encode states with localparam, for example localparam S0 = 3'd0;. Do not use `define for state names.

Pedestrian request latch
The ped_btn input is asynchronous to the clock. Pass it through a two-flip-flop synchronizer before using it. Latch the request in a register ped_req that is set when the synchronized button is high and cleared when the FSM leaves S4. A request made during S4 is ignored.

Simulation (Part A, 45 minutes)
A1. Download lab8_tb.v from the course page. It instantiates traffic_fsm with a tick every 10 clock cycles and prints the state and the light outputs every time the state changes.
A2. Run the simulation for 3000 ns. The testbench pulses ped_btn at 700 ns.
A3. Capture a waveform screenshot showing at least one complete cycle S0 -> S1 -> S2 -> S3 -> S4 -> S0 with the tick, state and ped_req signals visible.
A4. Check the transcript for the message "ALL TIMING CHECKS PASSED". If you see "TIMING ERROR in S1" or "TIMING ERROR in S3", your yellow interval is off by one; remember that a counter that starts at 0 and compares to 19 has counted 20 ticks.

Synthesis and implementation (Part B, 45 minutes)
B1. Create a new project for the lab board and add traffic_top.v, tick_gen.v, traffic_fsm.v and the provided constraints file lab8.xdc. Do not edit the constraints file; it already maps BTN0, BTN3, the LEDs and the clock.
B2. Run synthesis and read the messages. There must be no warnings containing the words "latch" or "multi-driven". If you see an inferred latch warning, check that every branch of your combinational always blocks assigns every output.
B3. Generate the bitstream and program the board.
B4. Verify on hardware with a stopwatch that yellow lasts 2 seconds and that pressing BTN0 during S0 shortens the green phase after 4 seconds and inserts the all-red pedestrian phase.

Check-off (both parts required)
1. Show the TA the simulation waveform and the "ALL TIMING CHECKS PASSED" message.
2. Demonstrate the hardware: a full cycle, a pedestrian request, and reset with BTN3.
3. Show the synthesis message log with no latch warnings.

Common problems
- The lights change every few nanoseconds on hardware: you used the simulation DIV value. Set DIV back to 10_000_000 in traffic_top.
- Nothing happens on hardware: reset is held. Check that rst_n is driven by ~BTN3 and not by BTN3 directly.
- The FSM skips S1: your timer was not cleared on the state transition.
- Multi-driven net errors: ped_req is assigned in two different always blocks. Assign each register in exactly one always block.

Report (due before your next lab)
Submit the state diagram, the state transition table, your three Verilog files, the simulation screenshot and a one-paragraph reflection on the bug that took you the longest to find.
"""

HANDOUT_MOTOR = """ECE 20001 - Electrical Engineering Fundamentals Lab
Lab 3: PWM Speed and Direction Control of a DC Motor with an H-Bridge

Read this entire handout before coming to lab. There is a short safety quiz at the start of the session, and you may not power the motor until the TA has checked your wiring.

1. Objectives
- Explain how pulse-width modulation (PWM) controls the average voltage applied to a load.
- Use an H-bridge driver to control both speed and direction of a brushed DC motor from an Arduino Uno.
- Measure motor voltage and current waveforms and relate the average voltage to duty cycle.
- Practice safe wiring of circuits that combine a microcontroller and an inductive load.

2. Equipment
- Arduino Uno R3 and USB cable
- L293D quadruple half-H driver (16-pin DIP). The L293D includes internal clamp diodes; the lab kit also contains four 1N4001 diodes for the optional external-diode exercise in Part E.
- Small brushed DC motor (rated 6 V, no-load current about 150 mA, stall current about 700 mA)
- Keysight E36313A triple-output bench power supply
- 10 kOhm potentiometer, 100 uF electrolytic capacitor (25 V), 0.1 uF ceramic capacitors (two)
- Oscilloscope with two 10:1 probes, digital multimeter
- Breadboard and jumper wires

3. Background
3.1 PWM
The Arduino function analogWrite(pin, value) produces a square wave with a duty cycle of value/255 on the PWM-capable pins (3, 5, 6, 9, 10, 11). On pins 5 and 6 the PWM frequency is about 980 Hz; on the other PWM pins it is about 490 Hz. The motor's inductance and mechanical inertia average the pulses, so the motor responds to the average voltage, which is approximately the duty cycle times the motor supply voltage (minus the driver's voltage drop).
3.2 The H-bridge
An H-bridge uses four switches so that the load can be connected to the supply in either polarity. The L293D contains four half-bridges; we use two of them (pins 1 to 8) to form one full H-bridge. Pin 1 (1,2EN) is the enable for the first pair. Pins 2 (1A) and 7 (2A) are the logic inputs that select direction, and pins 3 (1Y) and 6 (2Y) are the outputs that connect to the motor. Pin 16 (VCC1) is the logic supply (5 V from the Arduino), and pin 8 (VCC2) is the motor supply. Pins 4, 5, 12 and 13 are ground and also act as the heat sink; all of them must be connected to ground.
When 1A = HIGH and 2A = LOW the motor spins one way; when 1A = LOW and 2A = HIGH it spins the other way; when both inputs are equal the motor brakes. Applying the PWM signal to the enable pin controls speed.
3.3 Why the motor needs its own supply
A DC motor draws a large current when it starts or stalls, and its brushes generate electrical noise. The Arduino's 5V pin is supplied through the USB port or the board's regulator and can deliver only a few hundred milliamps; motor start-up current pulls this rail down, which causes the microcontroller to brown out and reset. For this reason the motor supply (VCC2, pin 8 of the L293D) must come from the bench power supply, never from the Arduino's 5V or 3.3V pins. The bench supply ground and the Arduino ground must be connected together (common ground); otherwise the logic signals from the Arduino have no reference and the H-bridge will behave erratically.

4. Bench supply settings (mandatory)
Use output 2 of the E36313A for the motor.
  Voltage: 6.0 V
  Current limit: 400 mA
Set the current limit before connecting the motor: short the output leads through the supply's front-panel test procedure shown in lab, or simply set the limit with the output off. If the supply goes into constant-current (CC) mode while the motor is running normally, something is wrong (for example, the motor is stalled or the outputs are shorted); turn the output off and check the wiring. Do not raise the current limit above 400 mA without asking the TA. The L293D is rated for 600 mA per channel and overheats quickly near that limit.
Place the 100 uF electrolytic capacitor across VCC2 and ground close to the L293D (observe the polarity: the stripe marks the negative lead), and place a 0.1 uF ceramic capacitor directly across the motor terminals to reduce brush noise.

5. Procedure
Part A - Wiring check without the motor (15 minutes)
A1. Insert the L293D across the center channel of the breadboard. Connect pins 4, 5, 12 and 13 to ground.
A2. Connect pin 16 to the Arduino 5V pin and pin 8 to bench supply output 2 (supply output OFF).
A3. Connect the Arduino GND to the bench supply negative terminal (common ground).
A4. Connect Arduino pin 5 to L293D pin 1 (enable), Arduino pin 7 to pin 2 (1A), and Arduino pin 8 to pin 7 (2A).
A5. Ask the TA to check your wiring. The TA initials your notebook. Do not turn on the bench supply before this.

Part B - Direction control (15 minutes)
B1. Upload lab3_direction.ino from the course page. It alternates direction every 3 seconds with the enable pin held HIGH.
B2. Connect the motor to pins 3 and 6 and turn on supply output 2. Confirm that the motor reverses every 3 seconds.
B3. Measure the voltage across the motor with the DMM in each direction and record it. Expect roughly 1.5 V to 2 V less than the supply because of the drop across the L293D's output transistors.

Part C - Speed control with PWM (30 minutes)
C1. Connect the potentiometer as a voltage divider between 5 V and GND with the wiper to A0.
C2. Write a sketch that reads A0 with analogRead, maps the 0 to 1023 range to 0 to 255, and writes it to pin 5 with analogWrite. Keep the direction pins fixed.
C3. Use the oscilloscope to view the enable signal (pin 1) on channel 1 and the voltage across the motor on channel 2. Use the scope's math function or a differential measurement for channel 2 if neither motor terminal is at ground.
C4. Record the duty cycle and the average motor voltage at five potentiometer settings, and plot average voltage against duty cycle.
C5. Find the lowest duty cycle at which the motor starts from rest, and the lowest duty cycle at which it keeps running once started. Explain the difference in your report.

Part D - Current measurement (15 minutes)
D1. With the motor running at about 50 % duty cycle, read the current on the bench supply display.
D2. Gently load the motor shaft with your fingers (do not stall it for more than one second) and observe the current increase. If the supply enters CC mode, release the shaft immediately.

Part E - Optional: external flyback diodes (15 minutes)
E1. The L293D has internal clamp diodes, so external diodes are not needed in this lab. If you want to see their effect, the TA will give you an L293 (no internal diodes) and you can add the four 1N4001 diodes from each output to VCC2 and to ground.

6. Troubleshooting guide
- The Arduino resets or the USB connection drops when the motor starts: the motor is being powered from the Arduino (check pin 8 of the L293D), or the grounds are not common, or the 100 uF capacitor is missing.
- The motor only turns in one direction: check pins 2 and 7 and the sketch's digitalWrite calls.
- The motor does not turn at all but the supply shows current: the motor may be stalled or the L293D enable pin is LOW.
- The L293D is very hot: check that all four ground pins are connected and that the current limit has not been raised.

7. Check-off
Demonstrate direction reversal and speed control with the potentiometer, and show the TA your duty-cycle versus voltage table. Both are required.

8. Report
Include the wiring diagram, the table and plot from Part C, the starting and running duty cycles from C5 with an explanation, and the current measurements from Part D. Answer: why must the motor supply and the Arduino share a ground, and why does the Arduino reset if the motor is powered from its 5V pin?

9. Safety
Motors can pinch fingers and the L293D can become hot enough to burn. Turn the supply output off before changing wiring. Never leave a stalled motor powered. Tie back long hair and keep loose sleeves away from the motor shaft.
"""


def kw(*groups: list[str]) -> dict:
    return {"type": "keywords", "groups": [list(g) for g in groups]}


def num(value: float, unit: str, rel_tol: float = 0.02, allow_abs: bool = False) -> dict:
    return {"type": "numeric", "value": value, "unit": unit, "rel_tol": rel_tol, "allow_abs": allow_abs}


ITEMS: list[dict] = [
    # ---------------- concept ----------------
    dict(id="concept_01_floating_input", category="concept",
         user="Why does my Arduino digital input read random HIGH/LOW values when nothing is connected to it, and what do pull-up and pull-down resistors do about it?",
         checks=[kw([r"float", r"undefined", r"indeterminate", r"high[- ]impedance", r"not connected to"],
                    [r"pull[- ]?up"], [r"pull[- ]?down"])]),
    dict(id="concept_02_decoupling_cap", category="concept",
         user="Our lab handout says to put a 0.1 uF capacitor between VCC and GND right next to every IC. The bench supply is already DC, so what is the capacitor actually for?",
         checks=[kw([r"decoupl", r"bypass"],
                    [r"noise", r"transient", r"spike", r"current (demand|draw|surge)", r"switching", r"high[- ]frequency", r"inductance"])]),
    dict(id="concept_03_probe_10x_ac_coupling", category="concept",
         user="What does the 10X switch on an oscilloscope probe actually do, and when should I use AC coupling instead of DC coupling on a scope channel?",
         checks=[kw([r"attenuat", r"divid", r"1/10", r"10:1", r"factor of (10|ten)"],
                    [r"dc (offset|component|level|bias)", r"block(s|ing)? (the )?dc", r"remov(e|es|ing) (the )?dc"])]),
    dict(id="concept_04_blocking_nonblocking", category="concept",
         user="In Verilog, what's the difference between blocking (=) and non-blocking (<=) assignments, and which one should I use inside an always @(posedge clk) block?",
         checks=[kw([r"non-?blocking", r"<="], [r"sequential", r"clocked", r"flip[- ]?flop", r"register", r"posedge"])]),
    dict(id="concept_05_opamp_golden_rules", category="concept",
         user="Why do people say the two inputs of an op-amp with negative feedback are at the same voltage? Does that mean current flows between them?",
         checks=[kw([r"virtual (short|ground)", r"same (voltage|potential)", r"equal", r"difference .*(zero|0)", r"v\+\s*=\s*v-", r"v_?\+\s*(=|≈)\s*v_?-"],
                    [r"no current", r"zero current", r"(infinite|very high|high) input (impedance|resistance)", r"negligible", r"(essentially|virtually|practically) (no|zero)"])]),

    # ---------------- numeric (student shows work; reference is the correct value) ----------------
    dict(id="numeric_01_rc_time_constant", category="numeric",
         user="Pre-lab check: R = 10 kOhm and C = 4.7 uF in series. I calculated the time constant as tau = 4.7 ms. Is that right?",
         checks=[num(0.047, "s", 0.02)]),
    dict(id="numeric_02_noninverting_gain", category="numeric",
         user="I'm building a non-inverting amplifier with Rf = 47 kOhm (output to inverting input) and Rg = 4.7 kOhm (inverting input to ground). I wrote the gain as Rf/Rg = 10. Can you check my gain?",
         checks=[num(11.0, "", 0.01)]),
    dict(id="numeric_03_loaded_divider", category="numeric",
         user="Voltage divider: 12 V supply, R1 = 10 kOhm on top, R2 = 10 kOhm on the bottom, and I connected a 10 kOhm load resistor in parallel with R2. I expected Vout = 6 V. What output voltage should I actually expect?",
         checks=[num(4.0, "V", 0.02)]),
    dict(id="numeric_04_rc_cutoff", category="numeric",
         user="For my RC low-pass filter, R = 1.6 kOhm and C = 100 nF. I got a cutoff frequency of 6.25 kHz from 1/(RC). Does that look right to you?",
         checks=[num(994.7, "Hz", 0.03)]),
    dict(id="numeric_05_led_resistor", category="numeric",
         user="I want 15 mA through a red LED (forward voltage about 2.0 V) from a 5 V Arduino pin. I calculated R = 5 V / 15 mA = 333 Ohm. Is that the right resistor value?",
         checks=[num(200.0, "ohm", 0.03)]),
    dict(id="numeric_06_555_astable", category="numeric",
         user="555 timer in astable mode with R1 = 1 kOhm, R2 = 10 kOhm, C = 10 uF. I used f = 1.44 / ((R1 + R2) C) and got 13.1 Hz. What frequency should I expect on the scope?",
         checks=[num(6.857, "Hz", 0.03)]),

    # ---------------- troubleshooting ----------------
    dict(id="trouble_01_led_polarity", category="troubleshooting",
         user="My LED doesn't light. Circuit: Arduino pin 9 -> 220 Ohm resistor -> LED short leg (the side with the flat edge), and the LED long leg goes to GND. pinMode(9, OUTPUT) and digitalWrite(9, HIGH) are in my sketch, and I measure 5 V on pin 9. What's wrong?",
         checks=[kw([r"revers", r"backward", r"flip", r"polarity", r"wrong (way|direction|orientation)", r"turn(ed)? (it )?around", r"swap"],
                    [r"anode", r"cathode", r"long(er)? leg", r"short(er)? leg", r"flat"])]),
    dict(id="trouble_02_breadboard_same_row", category="troubleshooting",
         user="I built a voltage divider on the breadboard: 5 V to the top of R1, and R1 goes into row 12 holes a and d (both of its legs), then R2 from row 12 to ground. The midpoint reads 5 V instead of about 2.5 V. Both resistors measure fine out of the board. What did I do wrong?",
         checks=[kw([r"same (row|strip|node|column|group)", r"short(ed|ing|s)?\b", r"connected together", r"bypass", r"both (legs|leads|ends) .*(row|connected)"])]),
    dict(id="trouble_03_opamp_saturated", category="troubleshooting",
         user="My inverting amplifier (LM741, +/-12 V supplies, Rin = 1 kOhm, Rf = 10 kOhm) has its output stuck at about +10.5 V no matter what input I give it. I connected Rf from the output (pin 6) to pin 3, and Rin from my signal to pin 3 too, with pin 2 grounded. What's going on?",
         checks=[kw([r"pin 2", r"inverting input", r"(-|minus) input", r"negative feedback", r"positive feedback"],
                    [r"saturat", r"rail", r"comparator", r"positive feedback", r"swapped", r"wrong (pin|input)"])]),
    dict(id="trouble_04_serial_garbage", category="troubleshooting",
         user="The Arduino Serial Monitor only shows garbage characters like 'ÿ⸮⸮x' instead of my sensor readings. My sketch calls Serial.begin(115200) in setup() and Serial.println(value) in loop(). The Serial Monitor is open on the right COM port. What should I check?",
         checks=[kw([r"baud"], [r"115200", r"9600", r"match", r"same (rate|speed)"])]),
    dict(id="trouble_05_fgen_double_amplitude", category="troubleshooting",
         user="I set the function generator to a 2 Vpp sine wave and connected it straight to the scope with a BNC cable, but the scope reads 4 Vpp. The probe/channel settings are all 1X. Why is it double?",
         checks=[kw([r"50\s*(Ω|ohm|-ohm)", r"\b50\b"], [r"high[- ]?z", r"hi[- ]?z", r"high[- ]impedance", r"load (setting|impedance)", r"terminat", r"output load"])]),

    # ---------------- code ----------------
    dict(id="code_01_assignment_in_if", category="code",
         user="My LED turns on all the time, even when the button isn't pressed. Here's my loop:\n```cpp\nconst int buttonPin = 2;\nconst int ledPin = 13;\nvoid setup() {\n  pinMode(buttonPin, INPUT_PULLUP);\n  pinMode(ledPin, OUTPUT);\n}\nvoid loop() {\n  int buttonState = digitalRead(buttonPin);\n  if (buttonState = LOW) {\n    digitalWrite(ledPin, HIGH);\n  } else {\n    digitalWrite(ledPin, LOW);\n  }\n}\n```",
         checks=[kw([r"==", r"comparison", r"assign(ment|s|ing)"])]),
    dict(id="code_02_volatile_isr", category="code",
         user="My encoder count never changes in loop(), even though I can see pulses on the scope at pin 2. What's wrong?\n```cpp\nint count = 0;\nvoid onPulse() { count++; }\nvoid setup() {\n  Serial.begin(9600);\n  attachInterrupt(digitalPinToInterrupt(2), onPulse, RISING);\n}\nvoid loop() {\n  int last = count;\n  while (count == last) { }\n  Serial.println(count);\n}\n```",
         checks=[kw([r"volatile"])]),
    dict(id="code_03_int_overflow", category="code",
         user="On my Arduino Uno this prints a negative number instead of 60000. Why?\n```cpp\nvoid setup() {\n  Serial.begin(9600);\n  int samples = 300;\n  int periodUs = 200;\n  long totalUs = samples * periodUs;\n  Serial.println(totalUs);\n}\nvoid loop() {}\n```",
         checks=[kw([r"overflow", r"16[- ]?bit", r"32,?767", r"wrap"], [r"\blong\b", r"\(long\)", r"uint32_t", r"int32_t", r"unsigned", r"\bL\b", r"300L", r"200L"])]),
    dict(id="code_04_verilog_latch", category="code",
         user="Synthesis gives me a warning about an inferred latch for `y` in this module. Why, and how do I fix it?\n```verilog\nmodule mux_en(input wire a, input wire b, input wire sel, input wire en, output reg y);\n  always @(*) begin\n    if (en) begin\n      if (sel) y = b;\n      else     y = a;\n    end\n  end\nendmodule\n```",
         checks=[kw([r"latch"], [r"\belse\b", r"default", r"every (branch|path|case)", r"all (branches|paths|cases|conditions)", r"en\s*(is|=|==)\s*(0|low|false)"])]),
    dict(id="code_05_verilog_blocking_shift", category="code",
         user="This is supposed to be a 3-stage shift register, but in simulation q3 changes on the same clock edge as d, as if there is only one flip-flop. What's wrong?\n```verilog\nmodule shift3(input wire clk, input wire d, output reg q1, output reg q2, output reg q3);\n  always @(posedge clk) begin\n    q1 = d;\n    q2 = q1;\n    q3 = q2;\n  end\nendmodule\n```",
         checks=[kw([r"non-?blocking", r"<="])]),

    # ---------------- long context (handout pasted, then a question about it) ----------------
    dict(id="long_01_rc_handout_partC", category="long_context",
         user="Here is the handout for this week's lab:\n\n" + HANDOUT_RC + "\n\nQuestion: For Part C, which resistor, capacitor and square-wave frequency am I supposed to use, and what time constant should I expect to measure (theoretical, using the nominal values)?",
         checks=[num(0.000726, "s", 0.02), kw([r"3\.3\s*k", r"3300"], [r"200\s*hz"])]),
    dict(id="long_02_fsm_handout_reset_yellow", category="long_context",
         user="I'm working on this lab:\n\n" + HANDOUT_FSM + "\n\nQuestion: Which button is the reset and is the reset signal in my design active-high or active-low? Also, how many ticks should my timer count for a yellow light?",
         checks=[kw([r"btn\s*3", r"button 3"], [r"active[- ]low"], [r"\b20\b"])]),
    dict(id="long_03_motor_handout_supply", category="long_context",
         user="Lab handout:\n\n" + HANDOUT_MOTOR + "\n\nQuestion: My motor twitches and the Arduino keeps resetting. Right now I'm powering the motor through the L293D from the Arduino's 5V pin. What does the handout say I should do instead, and what voltage and current limit should I set?",
         checks=[kw([r"bench (power )?supply", r"separate supply", r"external supply", r"output 2"],
                    [r"400\s*m\s*a", r"0\.4\s*a\b"], [r"6(\.0)?\s*v\b"], [r"common ground", r"ground(s)? (together|connected)", r"connect(ed)? (the )?grounds", r"shared? ground", r"\bgnd\b"])]),
]


def build(out: Path) -> list[dict]:
    rows = []
    for it in ITEMS:
        rows.append({
            "id": it["id"],
            "category": it["category"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": it["user"]},
            ],
            "checks": it["checks"],
        })
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).with_name("eval_set.jsonl")))
    args = ap.parse_args()
    rows = build(Path(args.out))
    cats: dict[str, int] = {}
    for r in rows:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    print(f"wrote {len(rows)} items to {args.out}: {cats}")


if __name__ == "__main__":
    main()
