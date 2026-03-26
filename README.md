\# Hybrid AI Security System (HASS)



\## Project Overview

Modern physical security infrastructures face critical vulnerabilities from facial occlusion (e.g., masks, balaclavas), which frequently lead to false access grants and erroneous lockouts. 



This project is a real-time, deterministic access control framework. It fuses a 128-dimensional face-recognition embedding engine with a fine-tuned YOLOv8s convolutional classifier. By combining HOG, Haar Cascades, and a custom Center-Crop Failsafe, the system achieves \*\*98.7% real-world accuracy\*\* and operates at 17-21 FPS on standard CPU hardware.



\## System Architecture Pipeline

1\. \*\*Spatial Extraction:\*\* HOG -> Haar -> Center Silhouette Failsafe

2\. \*\*Normalization:\*\* Face Alignment -> 25% Contextual Padding -> 112x112 Crop

3\. \*\*Semantic Engine:\*\* YOLOv8-cls (Masked, Partial Mask, No Mask)

4\. \*\*Biometric Engine:\*\* 128-D Euclidean Distance Identity Verification

5\. \*\*Security Matrix:\*\* 6-Case Logic Gate for automated access control



\## Installation

1\. Clone this repository:

&#x20;  `git clone https://github.com/Raman17089/Hybrid-AI-Security-System.git`

2\. Install the required libraries:

&#x20;  `pip install -r requirements.txt`

3\. Place your authorized employee images in the `/database` folder.



\## How to Run

To start the live webcam security feed, run:

`python live\_system.py`



\## Performance

\* \*\*Overall Accuracy:\*\* 98.7%

\* \*\*No Mask F1-Score:\*\* 1.00

\* \*\*Partial Mask F1-Score:\*\* 0.99

\* \*\*Heavy Mask F1-Score:\*\* 0.97

