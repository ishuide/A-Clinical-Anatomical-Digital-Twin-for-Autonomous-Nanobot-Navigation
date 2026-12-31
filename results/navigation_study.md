# Coronary navigation study

The rigid model and force limits are unchanged. Selection used ten tuning seeds on seven training trees. The best new variant was selected by arrivals, then contact-free arrivals, then lowest mean contact fraction. The existing controller remained the reference.

| Tuning variant | Reached | Contact-free arrivals |
|---|---:|---:|
|adaptive|81 / 400|17|
|early|78 / 400|16|
|clearance|81 / 400|17|
|reference|82 / 400|17|

Selected variant **clearance**. The new controller ran on every resting target with seeds 1000–1019. Passive and Graph-Guided controls come from the existing cohort cache. Below half flow the variant delegates to Graph-Guided. Reduced-flow candidate rows reuse those results by construction, without independent reruns. Compute times for reused rows refer to the original controller.

Wilson 95% intervals use 20 seeds. Paired Student-t 95% intervals use differences within each seed in percentage points. Contact is the mean within-episode fraction of contact steps. Time covers successful runs. Clearance is the mean minimum. Disease groups describe this sample only. The 0076 inlet and missing graft flows remain unchanged.

## Pooled

### Rest (100%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|1040|16.92 [6.29, 38.22]|3.46 [0.47, 21.45]|840|0|24|16.54340|47658|833|20.41|0.94|3.5|
|Graph-Guided (Streamline Selection)|1040|18.94 [7.44, 40.45]|4.81 [0.83, 23.35]|823|0|20|12.04093|38531|786|23.07|1.18|55.4|
|Anticipation clearance|1040|18.85 [7.38, 40.35]|4.90 [0.86, 23.48]|822|0|22|12.21360|40804|785|26.88|0.84|75.9|

Candidate vs passive 1.92 [1.15, 2.70] pp. Candidate vs Graph-Guided -0.10 [-0.84, 0.65] pp.

### Balloon (2%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|1040|13.65 [4.53, 34.49]|12.79 [4.10, 33.47]|676|0|222|2.42554|30836|138|385.05|16.00|2.8|
|Graph-Guided (Streamline Selection)|1040|50.29 [30.17, 70.31]|50.19 [30.09, 70.23]|324|0|193|0.00013|2|1|586.86|13.89|53.3|
|Anticipation clearance|1040|50.29 [30.17, 70.31]|50.19 [30.09, 70.23]|324|0|193|0.00013|2|1|586.86|13.89|53.3|

Candidate vs passive 36.63 [34.71, 38.56] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.

### Balloon + shifts

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|1040|13.75 [4.58, 34.60]|12.79 [4.10, 33.47]|679|0|218|3.04062|35624|146|393.95|15.70|3.5|
|Graph-Guided (Streamline Selection)|1040|42.02 [23.45, 63.16]|42.02 [23.45, 63.16]|502|0|101|0.00013|2|2|570.01|14.66|65.8|
|Anticipation clearance|1040|42.02 [23.45, 63.16]|42.02 [23.45, 63.16]|502|0|101|0.00013|2|2|570.01|14.66|65.8|

Candidate vs passive 28.27 [26.12, 30.42] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.


## Held out

### Rest (100%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|240|16.67 [6.14, 37.93]|3.33 [0.44, 21.27]|200|0|0|22.02325|3582|192|15.92|0.99|3.4|
|Graph-Guided (Streamline Selection)|240|16.67 [6.14, 37.93]|3.33 [0.44, 21.27]|199|0|1|15.50895|3059|171|23.27|0.68|56.2|
|Anticipation clearance|240|17.50 [6.61, 38.86]|5.00 [0.89, 23.61]|198|0|0|14.15237|1664|160|28.65|0.74|68.6|

Candidate vs passive 0.83 [-0.91, 2.58] pp. Candidate vs Graph-Guided 0.83 [-0.37, 2.03] pp.

### Balloon (2%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|240|13.33 [4.37, 34.11]|11.67 [3.55, 32.13]|160|0|48|4.79972|10452|36|260.94|21.59|2.7|
|Graph-Guided (Streamline Selection)|240|40.42 [22.20, 61.72]|40.00 [21.88, 61.34]|56|0|87|0.00058|2|1|489.65|15.93|50.6|
|Anticipation clearance|240|40.42 [22.20, 61.72]|40.00 [21.88, 61.34]|56|0|87|0.00058|2|1|489.65|15.93|50.6|

Candidate vs passive 27.08 [21.73, 32.43] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.

### Balloon + shifts

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|240|14.17 [4.80, 35.08]|10.83 [3.16, 31.13]|170|0|36|7.98559|16944|60|239.65|20.19|3.1|
|Graph-Guided (Streamline Selection)|240|28.33 [13.40, 50.25]|28.33 [13.40, 50.25]|154|0|18|0.00056|2|2|478.61|19.01|63.3|
|Anticipation clearance|240|28.33 [13.40, 50.25]|28.33 [13.40, 50.25]|154|0|18|0.00056|2|2|478.61|19.01|63.3|

Candidate vs passive 14.17 [7.70, 20.63] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.


## H

### Rest (100%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|240|16.67 [6.14, 37.93]|2.92 [0.35, 20.66]|200|0|0|10.90490|906|198|7.51|0.74|3.7|
|Graph-Guided (Streamline Selection)|240|17.50 [6.61, 38.86]|5.00 [0.89, 23.61]|198|0|0|6.07049|293|178|24.15|0.55|57.4|
|Anticipation clearance|240|17.92 [6.85, 39.32]|5.83 [1.15, 24.75]|197|0|0|6.02745|332|173|25.99|0.55|76.2|

Candidate vs passive 1.25 [-1.37, 3.87] pp. Candidate vs Graph-Guided 0.42 [-0.46, 1.29] pp.

### Balloon (2%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|240|16.67 [6.14, 37.93]|13.75 [4.58, 34.60]|200|0|0|3.25507|7404|42|341.18|19.67|2.8|
|Graph-Guided (Streamline Selection)|240|73.75 [51.85, 87.99]|73.75 [51.85, 87.99]|63|0|0|0.00000|0|0|555.40|15.50|53.8|
|Anticipation clearance|240|73.75 [51.85, 87.99]|73.75 [51.85, 87.99]|63|0|0|0.00000|0|0|555.40|15.50|53.8|

Candidate vs passive 57.08 [52.14, 62.03] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.

### Balloon + shifts

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|240|16.25 [5.91, 37.46]|12.50 [3.96, 33.13]|195|0|6|6.67953|14790|60|315.14|19.00|3.3|
|Graph-Guided (Streamline Selection)|240|59.17 [37.90, 77.47]|59.17 [37.90, 77.47]|98|0|0|0.00000|0|0|547.13|16.65|66.1|
|Anticipation clearance|240|59.17 [37.90, 77.47]|59.17 [37.90, 77.47]|98|0|0|0.00000|0|0|547.13|16.65|66.1|

Candidate vs passive 42.92 [39.28, 46.56] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.


## CAD

### Rest (100%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|260|15.38 [5.44, 36.48]|3.46 [0.47, 21.45]|220|0|0|21.92941|3972|203|23.76|1.00|3.4|
|Graph-Guided (Streamline Selection)|260|15.77 [5.65, 36.92]|5.77 [1.13, 24.66]|218|0|1|15.13834|3124|166|28.85|0.60|56.0|
|Anticipation clearance|260|16.54 [6.07, 37.79]|5.77 [1.13, 24.66]|217|0|0|14.42945|1710|170|34.84|0.67|73.9|

Candidate vs passive 1.15 [-0.17, 2.47] pp. Candidate vs Graph-Guided 0.77 [-0.34, 1.88] pp.

### Balloon (2%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|260|11.15 [3.31, 31.51]|10.38 [2.96, 30.58]|162|0|69|1.89518|4703|25|244.83|17.24|2.8|
|Graph-Guided (Streamline Selection)|260|42.69 [23.98, 63.76]|42.31 [23.68, 63.42]|62|0|87|0.00054|2|1|426.95|13.75|52.3|
|Anticipation clearance|260|42.69 [23.98, 63.76]|42.31 [23.68, 63.42]|62|0|87|0.00054|2|1|426.95|13.75|52.3|

Candidate vs passive 31.54 [28.95, 34.12] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.

### Balloon + shifts

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|260|11.54 [3.49, 31.98]|11.15 [3.31, 31.51]|166|0|64|1.95446|5069|25|282.54|17.07|3.2|
|Graph-Guided (Streamline Selection)|260|42.69 [23.98, 63.76]|42.69 [23.98, 63.76]|131|0|18|0.00051|2|2|451.39|13.70|58.8|
|Anticipation clearance|260|42.69 [23.98, 63.76]|42.69 [23.98, 63.76]|131|0|18|0.00051|2|2|451.39|13.70|58.8|

Candidate vs passive 31.15 [26.71, 35.60] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.


## KD

### Rest (100%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|440|17.27 [6.48, 38.61]|2.73 [0.31, 20.38]|340|0|24|18.79681|42720|372|20.22|1.20|3.4|
|Graph-Guided (Streamline Selection)|440|21.36 [8.89, 43.06]|3.41 [0.46, 21.38]|327|0|19|14.72961|35046|374|16.75|1.84|54.1|
|Anticipation clearance|440|20.45 [8.34, 42.09]|3.86 [0.57, 22.03]|328|0|22|15.57953|38694|374|18.39|1.19|74.8|

Candidate vs passive 3.18 [1.48, 4.89] pp. Candidate vs Graph-Guided -0.91 [-2.22, 0.40] pp.

### Balloon (2%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|440|12.05 [3.74, 32.59]|12.05 [3.74, 32.59]|234|0|153|2.83773|18729|71|489.36|15.58|2.8|
|Graph-Guided (Streamline Selection)|440|44.32 [25.27, 65.19]|44.32 [25.27, 65.19]|139|0|106|0.00000|0|0|731.23|13.88|53.9|
|Anticipation clearance|440|44.32 [25.27, 65.19]|44.32 [25.27, 65.19]|139|0|106|0.00000|0|0|731.23|13.88|53.9|

Candidate vs passive 32.27 [28.44, 36.11] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.

### Balloon + shifts

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|440|12.27 [3.85, 32.86]|12.27 [3.85, 32.86]|238|0|148|2.38864|15765|61|500.79|15.66|3.5|
|Graph-Guided (Streamline Selection)|440|32.73 [16.47, 54.55]|32.73 [16.47, 54.55]|213|0|83|0.00000|0|0|672.36|15.14|69.4|
|Anticipation clearance|440|32.73 [16.47, 54.55]|32.73 [16.47, 54.55]|213|0|83|0.00000|0|0|672.36|15.14|69.4|

Candidate vs passive 20.45 [16.06, 24.85] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.


## SVGD

### Rest (100%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|100|20.00 [8.07, 41.60]|8.00 [1.95, 27.59]|80|0|0|6.15711|60|60|43.49|0.23|3.4|
|Graph-Guided (Streamline Selection)|100|20.00 [8.07, 41.60]|8.00 [1.95, 27.59]|80|0|0|6.48658|68|68|33.32|0.22|54.6|
|Anticipation clearance|100|20.00 [8.07, 41.60]|5.00 [0.89, 23.61]|80|0|0|6.48901|68|68|45.67|0.23|85.0|

Candidate vs passive 0.00 [0.00, 0.00] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.

### Balloon (2%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|100|20.00 [8.07, 41.60]|20.00 [8.07, 41.60]|80|0|0|0.00000|0|0|396.00|7.94|3.3|
|Graph-Guided (Streamline Selection)|100|40.00 [21.88, 61.34]|40.00 [21.88, 61.34]|60|0|0|0.00000|0|0|442.90|8.05|52.3|
|Anticipation clearance|100|40.00 [21.88, 61.34]|40.00 [21.88, 61.34]|60|0|0|0.00000|0|0|442.90|8.05|52.3|

Candidate vs passive 20.00 [20.00, 20.00] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.

### Balloon + shifts

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|100|20.00 [8.07, 41.60]|20.00 [8.07, 41.60]|80|0|0|0.00000|0|0|402.70|7.93|4.3|
|Graph-Guided (Streamline Selection)|100|40.00 [21.88, 61.34]|40.00 [21.88, 61.34]|60|0|0|0.00000|0|0|483.04|8.05|67.7|
|Anticipation clearance|100|40.00 [21.88, 61.34]|40.00 [21.88, 61.34]|60|0|0|0.00000|0|0|483.04|8.05|67.7|

Candidate vs passive 20.00 [20.00, 20.00] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.


## 0066_H_CORO_H

### Rest (100%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|120|16.67 [6.14, 37.93]|1.67 [0.12, 18.78]|100|0|0|18.11710|786|108|5.23|0.67|3.3|
|Graph-Guided (Streamline Selection)|120|18.33 [7.09, 39.78]|1.67 [0.12, 18.78]|98|0|0|9.32013|211|102|11.58|0.53|52.4|
|Anticipation clearance|120|18.33 [7.09, 39.78]|3.33 [0.44, 21.27]|98|0|0|8.54384|216|95|13.23|0.54|72.3|

Candidate vs passive 1.67 [-1.82, 5.16] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.

### Balloon (2%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|120|16.67 [6.14, 37.93]|14.17 [4.80, 35.08]|100|0|0|6.49115|7380|18|294.12|22.10|2.6|
|Graph-Guided (Streamline Selection)|120|59.17 [37.90, 77.47]|59.17 [37.90, 77.47]|49|0|0|0.00000|0|0|528.71|16.33|49.2|
|Anticipation clearance|120|59.17 [37.90, 77.47]|59.17 [37.90, 77.47]|49|0|0|0.00000|0|0|528.71|16.33|49.2|

Candidate vs passive 42.50 [31.62, 53.38] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.

### Balloon + shifts

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|120|16.67 [6.14, 37.93]|10.83 [3.16, 31.13]|100|0|0|13.34264|14766|42|216.42|20.20|3.7|
|Graph-Guided (Streamline Selection)|120|38.33 [20.61, 59.82]|38.33 [20.61, 59.82]|74|0|0|0.00000|0|0|510.45|19.64|72.7|
|Anticipation clearance|120|38.33 [20.61, 59.82]|38.33 [20.61, 59.82]|74|0|0|0.00000|0|0|510.45|19.64|72.7|

Candidate vs passive 21.67 [11.20, 32.13] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.


## 0068_H_CORO_KD

### Rest (100%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|120|13.33 [4.37, 34.11]|5.83 [1.15, 24.75]|80|0|24|21.78767|35298|78|50.89|1.63|3.3|
|Graph-Guided (Streamline Selection)|120|25.00 [11.19, 46.87]|6.67 [1.44, 25.86]|74|0|16|21.10318|27817|94|34.26|3.63|59.9|
|Anticipation clearance|120|20.00 [8.07, 41.60]|6.67 [1.44, 25.86]|74|0|22|21.17561|32981|83|48.08|2.19|73.5|

Candidate vs passive 6.67 [2.75, 10.59] pp. Candidate vs Graph-Guided -5.00 [-8.67, -1.33] pp.

### Balloon (2%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|120|1.67 [0.12, 18.78]|1.67 [0.12, 18.78]|10|0|108|3.84667|6924|36|879.38|27.83|2.8|
|Graph-Guided (Streamline Selection)|120|31.67 [15.72, 53.53]|31.67 [15.72, 53.53]|0|0|82|0.00000|0|0|1317.35|23.58|63.8|
|Anticipation clearance|120|31.67 [15.72, 53.53]|31.67 [15.72, 53.53]|0|0|82|0.00000|0|0|1317.35|23.58|63.8|

Candidate vs passive 30.00 [25.92, 34.08] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.

### Balloon + shifts

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|120|1.67 [0.12, 18.78]|1.67 [0.12, 18.78]|10|0|108|3.81667|6870|36|879.31|27.72|2.7|
|Graph-Guided (Streamline Selection)|120|18.33 [7.09, 39.78]|18.33 [7.09, 39.78]|29|0|69|0.00000|0|0|1117.31|23.47|58.7|
|Anticipation clearance|120|18.33 [7.09, 39.78]|18.33 [7.09, 39.78]|29|0|69|0.00000|0|0|1117.31|23.47|58.7|

Candidate vs passive 16.67 [12.28, 21.05] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.


## 0070_H_CORO_KD

### Rest (100%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|120|16.67 [6.14, 37.93]|0.83 [0.03, 17.48]|100|0|0|15.74497|1212|114|2.96|0.83|3.3|
|Graph-Guided (Streamline Selection)|120|18.33 [7.09, 39.78]|3.33 [0.44, 21.27]|98|0|0|8.96015|256|106|7.37|0.48|50.0|
|Anticipation clearance|120|19.17 [7.57, 40.70]|3.33 [0.44, 21.27]|97|0|0|9.13826|262|107|3.66|0.48|72.7|

Candidate vs passive 2.50 [-0.36, 5.36] pp. Candidate vs Graph-Guided 0.83 [-0.91, 2.58] pp.

### Balloon (2%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|120|16.67 [6.14, 37.93]|16.67 [6.14, 37.93]|100|0|0|0.00000|0|0|291.33|16.52|2.6|
|Graph-Guided (Streamline Selection)|120|40.83 [22.53, 62.10]|40.83 [22.53, 62.10]|71|0|0|0.00000|0|0|463.48|13.05|47.7|
|Anticipation clearance|120|40.83 [22.53, 62.10]|40.83 [22.53, 62.10]|71|0|0|0.00000|0|0|463.48|13.05|47.7|

Candidate vs passive 24.17 [15.59, 32.74] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.

### Balloon + shifts

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|120|16.67 [6.14, 37.93]|16.67 [6.14, 37.93]|100|0|0|0.00000|0|0|284.03|16.71|3.7|
|Graph-Guided (Streamline Selection)|120|23.33 [10.12, 45.14]|23.33 [10.12, 45.14]|92|0|0|0.00000|0|0|466.28|15.16|69.1|
|Anticipation clearance|120|23.33 [10.12, 45.14]|23.33 [10.12, 45.14]|92|0|0|0.00000|0|0|466.28|15.16|69.1|

Candidate vs passive 6.67 [-1.88, 15.21] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.


## 0073_H_CORO_H

### Rest (100%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|120|16.67 [6.14, 37.93]|4.17 [0.65, 22.45]|100|0|0|3.69270|120|90|9.78|0.80|4.0|
|Graph-Guided (Streamline Selection)|120|16.67 [6.14, 37.93]|8.33 [2.08, 28.01]|100|0|0|2.82086|82|76|36.73|0.56|62.5|
|Anticipation clearance|120|17.50 [6.61, 38.86]|8.33 [2.08, 28.01]|99|0|0|3.51107|116|78|38.75|0.56|80.2|

Candidate vs passive 0.83 [-0.91, 2.58] pp. Candidate vs Graph-Guided 0.83 [-0.91, 2.58] pp.

### Balloon (2%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|120|16.67 [6.14, 37.93]|13.33 [4.37, 34.11]|100|0|0|0.01899|24|24|388.23|17.24|2.9|
|Graph-Guided (Streamline Selection)|120|88.33 [67.87, 96.45]|88.33 [67.87, 96.45]|14|0|0|0.00000|0|0|582.09|15.11|58.5|
|Anticipation clearance|120|88.33 [67.87, 96.45]|88.33 [67.87, 96.45]|14|0|0|0.00000|0|0|582.09|15.11|58.5|

Candidate vs passive 71.67 [64.03, 79.30] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.

### Balloon + shifts

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|120|15.83 [5.69, 36.99]|14.17 [4.80, 35.08]|95|0|6|0.01642|24|18|413.86|17.71|3.0|
|Graph-Guided (Streamline Selection)|120|80.00 [58.40, 91.93]|80.00 [58.40, 91.93]|24|0|0|0.00000|0|0|583.80|15.63|59.4|
|Anticipation clearance|120|80.00 [58.40, 91.93]|80.00 [58.40, 91.93]|24|0|0|0.00000|0|0|583.80|15.63|59.4|

Candidate vs passive 64.17 [56.46, 71.87] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.


## 0075_H_CORO_CAD

### Rest (100%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|140|14.29 [4.86, 35.22]|2.14 [0.20, 19.51]|120|0|0|18.50085|1176|119|21.32|0.70|3.4|
|Graph-Guided (Streamline Selection)|140|16.43 [6.01, 37.66]|6.43 [1.36, 25.54]|117|0|0|9.51597|276|97|23.61|0.42|52.6|
|Anticipation clearance|140|16.43 [6.01, 37.66]|5.00 [0.89, 23.61]|117|0|0|9.85962|262|105|26.94|0.42|81.6|

Candidate vs passive 2.14 [-0.31, 4.59] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.

### Balloon (2%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|140|12.14 [3.78, 32.70]|11.43 [3.44, 31.85]|102|0|21|0.85536|1631|7|259.46|14.86|2.7|
|Graph-Guided (Streamline Selection)|140|60.71 [39.31, 78.67]|60.71 [39.31, 78.67]|55|0|0|0.00000|0|0|406.68|12.45|52.6|
|Anticipation clearance|140|60.71 [39.31, 78.67]|60.71 [39.31, 78.67]|55|0|0|0.00000|0|0|406.68|12.45|52.6|

Candidate vs passive 48.57 [45.21, 51.93] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.

### Balloon + shifts

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|140|11.43 [3.44, 31.85]|11.43 [3.44, 31.85]|96|0|28|1.37667|2891|7|299.38|13.18|3.8|
|Graph-Guided (Streamline Selection)|140|63.57 [41.94, 80.82]|63.57 [41.94, 80.82]|51|0|0|0.00000|0|0|455.35|12.12|63.0|
|Anticipation clearance|140|63.57 [41.94, 80.82]|63.57 [41.94, 80.82]|51|0|0|0.00000|0|0|455.35|12.12|63.0|

Candidate vs passive 52.14 [45.54, 58.75] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.


## 0076_H_CORO_CAD

### Rest (100%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|120|16.67 [6.14, 37.93]|5.00 [0.89, 23.61]|100|0|0|25.92939|2796|84|26.62|1.31|3.4|
|Graph-Guided (Streamline Selection)|120|15.00 [5.24, 36.04]|5.00 [0.89, 23.61]|101|0|1|21.69777|2848|69|34.96|0.85|59.9|
|Anticipation clearance|120|16.67 [6.14, 37.93]|6.67 [1.44, 25.86]|100|0|0|19.76091|1448|65|44.07|0.98|65.0|

Candidate vs passive 0.00 [0.00, 0.00] pp. Candidate vs Graph-Guided 1.67 [-0.73, 4.07] pp.

### Balloon (2%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|120|10.00 [2.79, 30.10]|9.17 [2.43, 29.07]|60|0|48|3.10830|3072|18|227.77|20.56|2.8|
|Graph-Guided (Streamline Selection)|120|21.67 [9.08, 43.39]|20.83 [8.57, 42.50]|7|0|87|0.00116|2|1|450.59|19.14|52.0|
|Anticipation clearance|120|21.67 [9.08, 43.39]|20.83 [8.57, 42.50]|7|0|87|0.00116|2|1|450.59|19.14|52.0|

Candidate vs passive 11.67 [8.00, 15.33] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.

### Balloon + shifts

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|120|11.67 [3.55, 32.13]|10.83 [3.16, 31.13]|70|0|36|2.62855|2178|18|262.89|19.58|2.6|
|Graph-Guided (Streamline Selection)|120|18.33 [7.09, 39.78]|18.33 [7.09, 39.78]|80|0|18|0.00111|2|2|446.76|21.17|53.9|
|Anticipation clearance|120|18.33 [7.09, 39.78]|18.33 [7.09, 39.78]|80|0|18|0.00111|2|2|446.76|21.17|53.9|

Candidate vs passive 6.67 [2.75, 10.59] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.


## 0147_H_CORO_SVGD

### Rest (100%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|100|20.00 [8.07, 41.60]|8.00 [1.95, 27.59]|80|0|0|6.15711|60|60|43.49|0.23|3.4|
|Graph-Guided (Streamline Selection)|100|20.00 [8.07, 41.60]|8.00 [1.95, 27.59]|80|0|0|6.48658|68|68|33.32|0.22|54.6|
|Anticipation clearance|100|20.00 [8.07, 41.60]|5.00 [0.89, 23.61]|80|0|0|6.48901|68|68|45.67|0.23|85.0|

Candidate vs passive 0.00 [0.00, 0.00] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.

### Balloon (2%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|100|20.00 [8.07, 41.60]|20.00 [8.07, 41.60]|80|0|0|0.00000|0|0|396.00|7.94|3.3|
|Graph-Guided (Streamline Selection)|100|40.00 [21.88, 61.34]|40.00 [21.88, 61.34]|60|0|0|0.00000|0|0|442.90|8.05|52.3|
|Anticipation clearance|100|40.00 [21.88, 61.34]|40.00 [21.88, 61.34]|60|0|0|0.00000|0|0|442.90|8.05|52.3|

Candidate vs passive 20.00 [20.00, 20.00] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.

### Balloon + shifts

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|100|20.00 [8.07, 41.60]|20.00 [8.07, 41.60]|80|0|0|0.00000|0|0|402.70|7.93|4.3|
|Graph-Guided (Streamline Selection)|100|40.00 [21.88, 61.34]|40.00 [21.88, 61.34]|60|0|0|0.00000|0|0|483.04|8.05|67.7|
|Anticipation clearance|100|40.00 [21.88, 61.34]|40.00 [21.88, 61.34]|60|0|0|0.00000|0|0|483.04|8.05|67.7|

Candidate vs passive 20.00 [20.00, 20.00] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.


## 0169_H_CORO_KD

### Rest (100%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|100|20.00 [8.07, 41.60]|3.00 [0.36, 20.78]|80|0|0|18.45239|5495|85|18.74|1.79|3.7|
|Graph-Guided (Streamline Selection)|100|22.00 [9.28, 43.74]|2.00 [0.17, 19.29]|75|0|3|14.33121|6511|81|18.07|1.50|54.3|
|Anticipation clearance|100|23.00 [9.91, 44.79]|2.00 [0.17, 19.29]|77|0|0|17.00935|4964|90|14.44|1.51|74.1|

Candidate vs passive 3.00 [-0.43, 6.43] pp. Candidate vs Graph-Guided 1.00 [-1.09, 3.09] pp.

### Balloon (2%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|100|20.00 [8.07, 41.60]|20.00 [8.07, 41.60]|80|0|0|0.00000|0|0|434.92|13.01|3.1|
|Graph-Guided (Streamline Selection)|100|68.00 [46.15, 84.05]|68.00 [46.15, 84.05]|32|0|0|0.00000|0|0|572.50|8.69|52.1|
|Anticipation clearance|100|68.00 [46.15, 84.05]|68.00 [46.15, 84.05]|32|0|0|0.00000|0|0|572.50|8.69|52.1|

Candidate vs passive 48.00 [43.30, 52.70] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.

### Balloon + shifts

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|100|20.00 [8.07, 41.60]|20.00 [8.07, 41.60]|80|0|0|0.00000|0|0|437.30|12.70|4.2|
|Graph-Guided (Streamline Selection)|100|51.00 [30.77, 70.91]|51.00 [30.77, 70.91]|49|0|0|0.00000|0|0|600.91|10.46|62.7|
|Anticipation clearance|100|51.00 [30.77, 70.91]|51.00 [30.77, 70.91]|49|0|0|0.00000|0|0|600.91|10.46|62.7|

Candidate vs passive 31.00 [24.58, 37.42] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.


## 0170_H_CORO_KD

### Rest (100%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|100|20.00 [8.07, 41.60]|1.00 [0.05, 17.74]|80|0|0|19.21442|715|95|5.62|0.67|3.2|
|Graph-Guided (Streamline Selection)|100|20.00 [8.07, 41.60]|1.00 [0.05, 17.74]|80|0|0|14.40306|462|93|5.65|0.59|52.0|
|Anticipation clearance|100|20.00 [8.07, 41.60]|3.00 [0.36, 20.78]|80|0|0|15.16394|487|94|4.37|0.60|79.7|

Candidate vs passive 0.00 [-3.04, 3.04] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.

### Balloon (2%)

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|100|11.00 [3.24, 31.33]|11.00 [3.24, 31.33]|44|0|45|7.87000|11805|35|313.40|17.13|2.6|
|Graph-Guided (Streamline Selection)|100|40.00 [21.88, 61.34]|40.00 [21.88, 61.34]|36|0|24|0.00000|0|0|507.88|14.90|51.1|
|Anticipation clearance|100|40.00 [21.88, 61.34]|40.00 [21.88, 61.34]|36|0|24|0.00000|0|0|507.88|14.90|51.1|

Candidate vs passive 29.00 [24.22, 33.78] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.

### Balloon + shifts

|Planner|N|Success %|Contact-free success %|Wrong|Inlet|Timeout|Contact %|Contact steps|Runs touching|Clearance µm|Time s|µs/step|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Passive Drift|100|12.00 [3.71, 32.53]|12.00 [3.71, 32.53]|48|0|40|5.93000|8895|25|370.15|17.61|3.7|
|Graph-Guided (Streamline Selection)|100|43.00 [24.22, 64.03]|43.00 [24.22, 64.03]|43|0|14|0.00000|0|0|457.17|17.28|89.4|
|Anticipation clearance|100|43.00 [24.22, 64.03]|43.00 [24.22, 64.03]|43|0|14|0.00000|0|0|457.17|17.28|89.4|

Candidate vs passive 31.00 [24.58, 37.42] pp. Candidate vs Graph-Guided 0.00 [0.00, 0.00] pp.
