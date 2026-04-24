# AILab_project
Classify quick draw image
AI LAB: PROJECT PROPOSAL 

Menniti Delia, Napolitano Sara 

Sketch Classification using Machine Learning Models on the QuickDraw-MNIST Dataset 

The objective of this project is to develop a system that recognizes hand-drawn sketches using machine learning classification models. For this purpose, we will use the QuickDraw-MNIST dataset, available at: https://huggingface.co/datasets/oriyonay/quickdraw-mnist. This dataset contains 100,000 grayscale images of size 64×64, divided into 20 classes, including objects such as airplanes, frogs, chairs, the Eiffel Tower, etc.  

Since the drawings are simplified and created by different users, the dataset presents a high level of variability, making the classification task both challenging and interesting. 

Given the nature of the problem, this project is framed as a multi-class classification task. Rather than focusing on only two models from the beginning, we plan to experiment with several classification algorithms covered during the course. The idea is to first establish a broad comparison across different approaches and then focus our analysis on the models that achieve the best performance, both in terms of accuracy and robustness. 

Before training the models, we will perform an initial data cleaning and preprocessing phase.  In addition, we will carry out an Exploratory Data Analysis to better understand the distribution of classes, identify potential imbalances, and explore patterns within the data. This step will help guide model selection and parameter tuning. 

The dataset will be split into training and test sets, and model performance will be evaluated using standard classification metrics such as accuracy, precision, recall and F1-score. We will also analyze confusion matrices to identify which classes are more difficult to distinguish and where models tend to make errors. 

Finally, as a practical and interactive outcome, we aim to develop a simple demo application where a user can draw a sketch and the trained model will attempt to classify it in real time. This will provide an intuitive way to evaluate the model’s behavior on unseen, user-generated data. 