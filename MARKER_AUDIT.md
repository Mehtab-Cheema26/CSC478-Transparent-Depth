# Attached marker fixtures and reference-mask interpretation

Status on 2026-11-28: fixture purpose identified; backing material transparency unresolved. Keep every released reference mask unchanged for this experiment.

The [TransCG paper, Sections III.B–E and Figure 3](https://arxiv.org/pdf/2202.08471) describes flat fixtures with infrared markers attached to objects for pose tracking. It obtains supervision by rendering scanned object geometry using measured poses. The [official collection repository](https://github.com/Galaxies99/TransCG-data-collector) also describes attaching fixtures and markers before scanning. These sources support identifying the dotted strips as tracking attachments. They do not establish the optical transparency of their backing material.

The paper separately describes temporarily covering transparent objects for the 3D scanning step. That procedure does not identify the material of the tracking fixtures visible in captured RGB images.

Our teammate observed attachments included in the released reference masks. Their inclusion can affect mask overlap scores when predictions omit attachments. We have not quantified that effect or established whether every attachment is labeled identically. Low recall also reflects missing object regions and detections, so the present evidence does not attribute the entire recall deficit to fixtures.

For the frozen expansion, score against the released masks including these regions. Preserve originals and document examples during visual review. Resolve optical transparency through a direct material specification or clarification from the dataset authors if it becomes necessary to interpret results. Any later alternative region analysis must preserve the original score and be reported as a separate sensitivity analysis agreed by the team.
