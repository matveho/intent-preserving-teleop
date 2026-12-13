<table>
<tr>
<td width="33%" align="center"><a href="screenshots/workspace-guided-aligning.png"><img src="thumbnails/F01.jpg" alt="Guided workspace: policy corrects alignment" width="300"></a><br>01<br><sub>Operator interface during guided alignment, combining Cartesian controls with the main MuJoCo viewport and two target alignment views.</sub></td>
<td width="33%" align="center"><a href="screenshots/workspace-guided-ready.png"><img src="thumbnails/F02.jpg" alt="Guided workspace: ready to insert" width="300"></a><br>02<br><sub>Guided control with the insertion gate open after lateral and angular policy corrections satisfy the settling thresholds.</sub></td>
<td width="33%" align="center"><a href="screenshots/workspace-guided-success.png"><img src="thumbnails/F03.jpg" alt="Guided insertion: success feedback" width="300"></a><br>03<br><sub>Terminal insertion state for seed 42029, showing a depth of 36.6 mm and the success indicators in the operator and camera panels.</sub></td>
</tr>
<tr>
<td width="33%" align="center"><a href="screenshots/alignment-and-depth-cameras.png"><img src="thumbnails/F04.jpg" alt="Two complementary alignment cameras" width="300"></a><br>04<br><sub>End on and lateral target views expose peg offset and insertion depth, with translucent fixture walls in the depth view.</sub></td>
<td width="33%" align="center"><a href="screenshots/testing-fixed-panel.png"><img src="thumbnails/F05.jpg" alt="Testing controls: Fixed" width="300"></a><br>05<br><sub>Fixed arbitration controls set the policy coefficient from zero to one while displaying peg offset, tilt, insertion depth and contact force.</sub></td>
<td width="33%" align="center"><a href="screenshots/testing-proximity-panel.png"><img src="thumbnails/F06.jpg" alt="Testing controls: Proximity" width="300"></a><br>06<br><sub>Proximity arbitration displays the requested and applied policy coefficients as authority varies with the distance to the hole opening.</sub></td>
</tr>
<tr>
<td width="33%" align="center"><a href="screenshots/testing-full-panel.png"><img src="thumbnails/F07.jpg" alt="Testing controls: Full" width="300"></a><br>07<br><sub>Full arbitration exposes independent confidence, agreement and proximity weights alongside normalized ensemble disagreement and inference time.</sub></td>
<td width="33%" align="center"><a href="screenshots/testing-direct-panel.png"><img src="thumbnails/F08.jpg" alt="Testing controls: Direct" width="300"></a><br>08<br><sub>Direct control disables policy authority while retaining Cartesian state readouts and continuous trial controls.</sub></td>
<td width="33%" align="center"><a href="screenshots/controls-feedback-vectors-cameras.png"><img src="thumbnails/F09.jpg" alt="Controls: precision, feedback and visualization" width="300"></a><br>09<br><sub>Operator controls expose precision scaling, hold, force feedback amplitude, camera selection and Cartesian velocity vector visualization.</sub></td>
</tr>
<tr>
<td width="33%" align="center"><a href="screenshots/training-collection-panel.png"><img src="thumbnails/F10.jpg" alt="Training: demonstration collection controls" width="300"></a><br>10<br><sub>Demonstration collection controls select the task profile and wall placement, with start, retry, discard and stop actions for episode management.</sub></td>
<td width="33%" align="center"><a href="screenshots/hold-and-reposition-panel.png"><img src="thumbnails/F11.jpg" alt="Hold and reposition controls" width="300"></a><br>11<br><sub>Hold suspends commanded motion while the operator repositions the stylus; Resume restores the relative control mapping.</sub></td>
<td width="33%" align="center"><a href="screenshots/recorded-collision-ui-replay.png"><img src="thumbnails/F12.jpg" alt="Recorded human collision, reconstructed in the UI" width="300"></a><br>12<br><sub>Terminal joint readings from assisted trial 3 are rendered with the collision outcome, Cartesian state readouts and target alignment views.</sub></td>
</tr>
<tr>
<td width="33%" align="center"><a href="scenes/robot-workspace-overview.png"><img src="thumbnails/F13.jpg" alt="Kinova Gen3 wall insertion workspace" width="300"></a><br>13<br><sub>The seven joint Kinova Gen3 model carries a cylindrical peg toward a wall mounted fixture under a six dimensional Cartesian command interface.</sub></td>
<td width="33%" align="center"><a href="scenes/peg-offset-before-alignment.png"><img src="thumbnails/F14.jpg" alt="Initial offset before policy alignment" width="300"></a><br>14<br><sub>The initial peg displacement is visible relative to the target opening before lateral and angular alignment corrections.</sub></td>
<td width="33%" align="center"><a href="scenes/guided-lateral-correction.png"><img src="thumbnails/F15.jpg" alt="Policy correction at the peg tip" width="300"></a><br>15<br><sub>Policy and blended translational velocity vectors originate at the peg tip during lateral alignment with axial insertion gated.</sub></td>
</tr>
<tr>
<td width="33%" align="center"><a href="scenes/approach-hole-lining.png"><img src="thumbnails/F16.jpg" alt="Approaching the colored hole interior" width="300"></a><br>16<br><sub>The peg approaches the yellow inner lining of the octagonal fixture, exposing the remaining clearance before contact.</sub></td>
<td width="33%" align="center"><a href="scenes/insertion-cutaway.png"><img src="thumbnails/F17.jpg" alt="Insertion depth in the transparent target" width="300"></a><br>17<br><sub>A translucent fixture reveals the peg position within the insertion channel while preserving the simulator contact geometry.</sub></td>
<td width="33%" align="center"><a href="scenes/successful-bottom-contact.png"><img src="thumbnails/F18.jpg" alt="Successful insertion at the inner base" width="300"></a><br>18<br><sub>The terminal peg configuration reaches the inner base of the fixture, satisfying the simulator insertion success criterion.</sub></td>
</tr>
<tr>
<td width="33%" align="center"><a href="scenes/peg-tip-alignment.png"><img src="thumbnails/F19.jpg" alt="Peg aligned with the opening" width="300"></a><br>19<br><sub>The target facing camera shows the peg cross section relative to the hole opening at the end of insertion.</sub></td>
<td width="33%" align="center"><a href="scenes/wrist-camera-view.png"><img src="thumbnails/F20.jpg" alt="Limitation: the configured wrist view is occluded" width="300"></a><br>20<br><sub>Tool geometry occludes the configured wrist camera during approach.</sub></td>
<td width="33%" align="center"><a href="scenes/human-policy-blended-vectors.png"><img src="thumbnails/F21.jpg" alt="Human, policy and blended velocity vectors" width="300"></a><br>21<br><sub>Cyan, magenta and orange arrows represent human, policy and blended linear commands, with 0.1 m/s mapped to a 10 cm vector.</sub></td>
</tr>
<tr>
<td width="33%" align="center"><a href="plots/demonstration-dataset.png"><img src="thumbnails/F22.jpg" alt="Demonstration dataset" width="300"></a><br>22<br><sub>The dataset contains 40 training and 10 validation episodes, totaling 44,235 control samples at 50 Hz; phase occupancy is derived from pose and contact state.</sub></td>
<td width="33%" align="center"><a href="plots/demonstration-trajectories.png"><img src="thumbnails/F23.jpg" alt="Demonstration trajectories" width="300"></a><br>23<br><sub>Peg tip trajectories from 50 demonstrations are expressed in the hole frame, showing lateral convergence and insertion depth for the training and validation partitions.</sub></td>
<td width="33%" align="center"><a href="plots/recorded-randomization.png"><img src="thumbnails/F24.jpg" alt="Demonstration randomization" width="300"></a><br>24<br><sub>Empirical clearance, friction and command delay distributions cover 30 varied and 20 robust demonstrations using the parameters saved for each episode.</sub></td>
</tr>
<tr>
<td width="33%" align="center"><a href="plots/data-scaling.png"><img src="thumbnails/F25.jpg" alt="Training data and success rate" width="300"></a><br>25<br><sub>ACT and MLP success rates are evaluated with 10, 20 and 40 training demonstrations; points show three development repeats and lines connect their means.</sub></td>
<td width="33%" align="center"><a href="plots/model-size-performance.png"><img src="thumbnails/F26.jpg" alt="Model size and success rate" width="300"></a><br>26<br><sub>Routine insertion success is plotted against parameter count for the selected human trained models, with 100 trials evaluated per candidate.</sub></td>
<td width="33%" align="center"><a href="plots/training-loss.png"><img src="thumbnails/F27.jpg" alt="Training loss" width="300"></a><br>27<br><sub>Normalized prior action L1 errors are shown for the deployed ACT and two MLP members; vertical markers identify the selected checkpoint steps.</sub></td>
</tr>
<tr>
<td width="33%" align="center"><a href="plots/inference-latency.png"><img src="thumbnails/F28.jpg" alt="Inference latency" width="300"></a><br>28<br><sub>The 95th percentile inference latency is measured over 370 observations per model and device and compared with the 20 ms control period.</sub></td>
<td width="33%" align="center"><a href="plots/blending-formulas.png"><img src="thumbnails/F29.jpg" alt="Blending weights" width="300"></a><br>29<br><sub>Proximity authority varies smoothly with distance; the Full mode surface shows confidence and agreement modulation at maximum normalized proximity.</sub></td>
<td width="33%" align="center"><a href="diagrams/system-control-path.png"><img src="thumbnails/F30.jpg" alt="System architecture and control path" width="300"></a><br>30<br><sub>PHANToM commands and ensemble predictions pass through arbitration, Cartesian motion limits and damped least squares inverse kinematics before MuJoCo integration.</sub></td>
</tr>
<tr>
<td width="33%" align="center"><a href="diagrams/policy-observations-ensemble.png"><img src="thumbnails/F31.jpg" alt="Policy inputs, action chunks and ensemble" width="300"></a><br>31<br><sub>Four 15 dimensional task observations form a 60 dimensional history input; one ACT and two MLPs predict 20 step Cartesian action chunks for temporal aggregation.</sub></td>
<td width="33%" align="center"><a href="plots/autonomous-success.png"><img src="thumbnails/F32.jpg" alt="Autonomous success rates" width="300"></a><br>32<br><sub>Autonomous success counts compare 100 routine trials with 26 recovery handoffs from 13 seeds across human trained policies, synthetic policies and a geometric controller.</sub></td>
<td width="33%" align="center"><a href="plots/autonomous-time-force.png"><img src="thumbnails/F33.jpg" alt="Completion time and contact force" width="300"></a><br>33<br><sub>Median successful completion time and the 95th percentile of episode peak contact force characterize the routine behavior of five human trained policies.</sub></td>
</tr>
<tr>
<td width="33%" align="center"><a href="plots/transfer-robustness.png"><img src="thumbnails/F34.jpg" alt="Transfer performance" width="300"></a><br>34<br><sub>Success counts are compared across six transfer conditions, with 20 trials per condition covering wall placement, clearance, delay, noise, offset and tilt.</sub></td>
<td width="33%" align="center"><a href="plots/human-pilot-overview.png"><img src="thumbnails/F35.jpg" alt="Human trial results" width="300"></a><br>35<br><sub>Direct and Proximity assisted control each achieve six successes in ten attempts; the duration plot includes all attempts and marks the condition means.</sub></td>
<td width="33%" align="center"><a href="plots/human-pilot-pairs.png"><img src="thumbnails/F36.jpg" alt="Paired trial outcomes" width="300"></a><br>36<br><sub>Outcome cells and connected duration measurements pair Direct and Proximity trials by identical task configuration across ten evaluation seeds.</sub></td>
</tr>
<tr>
<td width="33%" align="center"><a href="plots/human-pilot-ratings.png"><img src="thumbnails/F37.jpg" alt="Ratings and completion times" width="300"></a><br>37<br><sub>Discrete ease ratings are counted for all attempts, while successful completion times are shown for the six successful trials in each condition.</sub></td>
<td width="33%" align="center"><a href="plots/recorded-success-failure.png"><img src="thumbnails/F38.jpg" alt="Insertion and collision signals" width="300"></a><br>38<br><sub>Assisted trials 6 and 3 illustrate successful insertion and collision through lateral offset, peg tilt, insertion depth and contact force trajectories.</sub></td>
<td width="33%" align="center"><a href="plots/uncertainty-warning-limits.png"><img src="thumbnails/F39.jpg" alt="Uncertainty warnings" width="300"></a><br>39<br><sub>Warning counts compare failures detected at least 200 ms before termination with warnings during successful episodes for three ensemble configurations.</sub></td>
</tr>
<tr>
<td width="33%" align="center"><a href="scenes/guided-insertion-storyboard.png"><img src="thumbnails/F40.jpg" alt="Guided insertion in four stages" width="300"></a><br>40<br><sub>Four cutaway states show the transition from initial offset through policy alignment and insertion to inner base contact.</sub></td>
<td width="33%" align="center"><a href="plots/guided-policy-gate.png"><img src="thumbnails/F41.jpg" alt="Guided insertion gate" width="300"></a><br>41<br><sub>Policy lateral and angular velocities determine the guided insertion gate; the lower trace compares predicted axial speed with the permitted forward command.</sub></td>
<td width="33%" align="center"><a href="diagrams/guided-axis-and-gate.png"><img src="thumbnails/F42.jpg" alt="Guided mode: axis allocation and policy gate" width="300"></a><br>42<br><sub>Guided control assigns axial motion to human input and lateral and angular motion to the policy, with settling thresholds, hysteresis and a policy speed ceiling.</sub></td>
</tr>
<tr>
<td width="33%" align="center"><a href="diagrams/experiment-evidence-map.png"><img src="thumbnails/F43.jpg" alt="Dataset and experiment evidence map" width="300"></a><br>43<br><sub>The experiment structure connects demonstration selection and model training to autonomous benchmarks, paired human trials and guided control demonstrations.</sub></td>
<td width="33%" align="center"><a href="sequences/guided-policy-only-rollout.png"><img src="thumbnails/F44.jpg" alt="Guided insertion sequence" width="300"></a><br>44<br><sub>Six temporal samples show guided peg alignment and axial insertion in the main viewport and two target views; the cutaway reveals displacement along the insertion channel.</sub></td>
<td width="33%" align="center"><a href="sequences/autonomous-routine-comparison.png"><img src="thumbnails/F45.jpg" alt="Autonomous insertion sequence" width="300"></a><br>45<br><sub>Rows compare the human ensemble, synthetic ACT and geometric controller on a common insertion task; columns advance through six motion selected times using overview and depth views.</sub></td>
</tr>
<tr>
<td width="33%" align="center"><a href="sequences/autonomous-recovery-comparison.png"><img src="thumbnails/F46.jpg" alt="Autonomous recovery sequence" width="300"></a><br>46<br><sub>Matched recovery trajectories are compared at six times for the human ensemble, synthetic ACT and geometric controller, exposing lateral correction and subsequent axial insertion.</sub></td>
<td width="33%" align="center"><a href="sequences/autonomous-recovery-failure.png"><img src="thumbnails/F47.jpg" alt="Recovery failure sequence" width="300"></a><br>47<br><sub>The selected recovery failure is shown across six times and three controllers, allowing the stalled human ensemble trajectory to be compared with the reference insertion motions.</sub></td>
<td width="33%" align="center"><a href="Screenshot%20from%202026-12-07%2018-06-16.png"><img src="thumbnails/F48.jpg" alt="Original workstation screenshot 7 December" width="300"></a><br>48<br><sub>The PHANToM driver, Cartesian operator panel and MuJoCo alignment cameras are displayed together in the workstation capture from 7 December.</sub></td>
</tr>
<tr>
<td width="33%" align="center"><a href="screenshots/phantom-teleoperation.png"><img src="thumbnails/F49.jpg" alt="Operator controlling simulated arm with PHANToM" width="300"></a><br>49<br><sub>The operator uses the PHANToM stylus to control the simulated robot arm.</sub></td>
<td></td>
<td></td>
</tr>
</table>
