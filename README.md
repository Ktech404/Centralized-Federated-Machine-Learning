# Machine Learning: Centralized, Federated, and Adversarial Learning

## Project Overview:

This project explores three progressively more complex machine learning systems, using handwritten digit classification to investigate centralized learning, federated learning, and the security challenges associated with distributed training.

The project uses the MNIST dataset, consisting of 70,000 grayscale images of handwritten digits (0–9), each represented by a 28 × 28 pixel grid. The dataset is divided into 60,000 training images and 10,000 test images, providing a consistent classification task across all three implementations.

All three levels are developed using Python and PyTorch, retaining the same underlying classification task and a convolutional neural network (CNN) inspired by the LeNet architecture.

## Project Implementations:

### 1. Open the Project

Unzip the project files and open the extracted folder in your IDE (e.g., VS Code). Make sure you're in the root directory of the project before running any code.

`Level_1_Best_Model.pth` 
and
`Level_2_Best_Model.pth`
are the pretrained and saved model parameters for levels 1 and 2. 

`level3_model.pth` is also a pretrained and saved model for level 3, though it will be trained and tested during the demo.

### 2. Prepare the Environment

You can use an existing local Python environment or create and/or activate a Conda environment.

Install the required packages:

```bash
pip install torch torchvision numpy copy random
```

### 3. If Using Conda

Search your created Python environments:

```bash
conda env list
```

Activate the environment you prepared:

```bash
conda activate YourEnvironmentName
```

If a required package isn't installed in your configured environment:

```bash
conda install package_name_missed
```

### 4. Run the Project

From the root directory of the project, run the respective file for each level:

**Level 1 - Centralized Learning:**

```bash
python Level_1_solution.py
```

**Level 2 - Federated Learning:**

```bash
python Level_2_solution.py
```

**Level 3 - Malicious Client Detection:**

```bash
python Level_3_solution.py
```

On the other hand, you can run each file by pressing the play button in the upper-right corner of the VS Code editor.

For Level 3, `malicious_client.py` and `malicious_detection.py` must be located in the same directory as the main Level 3 file. These files contain the malicious update generation and client detection logic, respectively.