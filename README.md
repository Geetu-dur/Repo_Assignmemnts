## Applied AI Solutions for Business and Technology<br>
## Akhil Sai Kathula<br>

## Reflection

Across the seven projects in this course, I moved from the basic structure of a machine learning workflow to building classical models, a neural network, and a text classifier. Each assignment added a new piece of the machine learning lifecycle, and together they showed me how the pieces connect.

**The machine learning lifecycle.** The end-to-end California housing project showed me the full lifecycle for the first time: getting the data, exploring it, preparing it, choosing and training models, fine-tuning them, and evaluating the final system on a held-out test set. Later projects repeated this cycle on different problems: handwritten digits in Classification, Dimensionality Reduction and Neural Networks, chemical measurements of wine in Support Vector Machines, a synthetic moons dataset in Decision Trees, and SMS messages in Natural Language Processing. Seeing the same cycle on such different data made it clear that the steps stay the same while the details change.

**Data preprocessing, cleaning, and feature engineering.** In the housing project I handled missing values with median imputation, encoded categorical attributes with one-hot encoding, scaled numerical features, and combined these steps into reusable pipelines with `ColumnTransformer`. I also built custom transformers, including a cluster-similarity feature based on KMeans, and experimented with combining attributes into new ones. In the SVM project, I saw why scaling matters: `LinearSVC` failed to converge on the unscaled Wine data, even with one million iterations, and worked once `StandardScaler` was added. In the NLP project, preprocessing meant lowercasing text, removing punctuation and stopwords, and converting messages into numeric features with a Bag-of-Words `CountVectorizer`. For the neural network on MNIST, I scaled pixel values to the 0–1 range and set aside a validation set.

**Algorithms explored.** I worked with Linear Regression, Decision Tree and Random Forest regressors, and Support Vector Regression (housing); SGD and Random Forest classifiers (MNIST classification); linear and kernelized SVMs (Wine); Decision Trees and a hand-built forest of 1,000 trees combined by majority vote (moons); PCA, t-SNE, LLE, MDS and LDA (dimensionality reduction); and feed-forward neural networks built with Keras (MNIST and SMS spam).

**Training, testing, and evaluation.** I learned to use train/test splits, stratified sampling, and cross-validation, and that the right metric depends on the problem. In the Classification project, a "5 vs. not-5" detector scored around 90% accuracy, but a baseline that never predicts "5" scores almost the same because the classes are imbalanced. This led me to the confusion matrix, precision, recall, F1-score, the precision/recall trade-off, and ROC/AUC. I then repeated the analysis on my own for the digit "3". In the NLP project, I evaluated the spam classifier with accuracy, a classification report, a confusion matrix, and a side-by-side look at predictions on individual messages.

**Model optimization.** I used `GridSearchCV` and `RandomizedSearchCV` to tune hyperparameters: `max_leaf_nodes`, `max_depth` and `min_samples_split` for Decision Trees, `C` and `gamma` for the SVM, and kernel settings for the SVR in the housing exercises. In the neural network project, I used an exponentially growing learning rate to find a good learning rate, then trained with early stopping, model checkpoints, and TensorBoard learning curves. The Dimensionality Reduction project showed me that optimization is not always an improvement: PCA made the Random Forest on MNIST slower and less accurate, while the same technique sped up `SGDClassifier` by roughly five times. The SVM project also showed me that heavy tuning can slightly overfit the cross-validation folds, so the test score can come out lower than the cross-validation score.

**Python libraries, tools, and frameworks used.**

- pandas and NumPy for data handling and numerical work
- Matplotlib and Seaborn for visualizing data, learning curves, decision boundaries, and confusion matrices
- scikit-learn for pipelines, preprocessing, model training, cross-validation, hyperparameter search, and metrics
- SciPy for probability distributions in randomized search and for majority voting
- TensorFlow/Keras and TensorBoard for building, training, and monitoring neural networks
- NLTK, Hugging Face `datasets`, and `CountVectorizer` for the text classification project
- Graphviz and ipywidgets for the process flowchart and the interactive SMS classifier

**Skills developed and real-world relevance.** Doing the work by hand taught me to build clean pipelines, choose metrics that suit the data, tune and compare models fairly, and explain results in plain language. The assignments also asked me to connect the techniques to practical uses. I wrote about SVMs for spam detection and customer sentiment analysis, Decision Trees for insurance risk and e-commerce purchase prediction, and neural networks for forecasting sales and flagging suspicious transactions. These projects are academic exercises, not professional work, but they have given me a practical base for working on real business problems that involve prediction, classification, and text.

## AI Statement

I used Generative AI as a support tool across several assignments, and I want to be clear about which tool I named in each. In the Support Vector Machines, Decision Trees, and Natural Language Processing projects, I used Gemini: for code generation and for finding and fixing errors in the SVM project; for research, understanding the code, and running, debugging, and solving coding problems in the Decision Trees project; and for understanding the assignment instructions, learning how numerical text representation works, and troubleshooting code in the NLP project. In the Classification, Dimensionality Reduction, and Artificial Neural Networks projects, I referred only to "AI" without naming a tool, and I describe that use in the same general terms: AI helped me generate the code block for the digit "3" analysis, explain concepts such as precision, recall, and the problems with accuracy on imbalanced data, and structure my explanations (Classification); explain concepts such as how PCA differs from t-SNE and help me understand the code and results (Dimensionality Reduction); and identify and fix code errors, explain Python and Keras statements, and visualize the neural network's layers (Artificial Neural Networks). My Machine Learning Review notebook does not include an AI statement, so I make no claim about AI use there. Throughout, I treated AI as a learning and debugging aid, and I used its explanations to better understand the material and the results.

## Projects Completed in This Course

1. **Project 1 – Chapter 1: Machine Learning Review**<br>
   An end-to-end regression project on the California housing dataset, covering data exploration and visualization, a stratified train/test split, imputation, one-hot encoding, scaling, custom transformers, and full preprocessing pipelines. I compared Linear Regression, Decision Tree, and Random Forest models with cross-validation, tuned them with grid and randomized search, and evaluated the final system on the test set. The exercises added an SVR with hyperparameter search, feature selection with `SelectFromModel`, a custom KNN-based transformer, and a from-scratch `StandardScaler` clone.<br>
2. **Project 2 – Chapter 3: Classification**<br>
   A binary classifier on the MNIST digits that detects whether an image is a "5", built with `SGDClassifier` and compared against a `DummyClassifier` baseline and a `RandomForestClassifier`. I evaluated it with cross-validation, confusion matrices, precision, recall, F1-score, precision/recall threshold trade-offs, and ROC/AUC. I learned why accuracy alone can mislead on imbalanced data, and I repeated the full evaluation for the digit "3" as an extension.<br>
3. **Project 3 – Chapter 5: Support Vector Machines**<br>
   A multiclass classifier for the scikit-learn Wine dataset (178 samples, 13 chemical features, 3 cultivators), starting with `LinearSVC`. I saw convergence fail without scaling and then fixed it with `StandardScaler` in a pipeline, which lifted cross-validated accuracy from about 91% to about 97.7%. I then tried a kernelized `SVC` tuned with `RandomizedSearchCV` over `C` and `gamma`, evaluated it on the test set, and plotted actual versus predicted classes.<br>
4. **Project 4 – Chapter 6: Decision Trees**<br>
   A Decision Tree classifier for the synthetic moons dataset (10,000 samples with noise), tuned with `GridSearchCV` over `max_leaf_nodes`, `max_depth` and `min_samples_split`, and visualized with `plot_tree`. I then built a "forest" by training 1,000 trees on random 100-instance subsets and combining their predictions by majority vote, and plotted the resulting decision boundary. I also answered written questions on Gini impurity, overfitting, and business uses of Decision Trees.<br>
5. **Project 5 – Chapter 8: Dimensionality Reduction**<br>
   Experiments on MNIST comparing `RandomForestClassifier` and `SGDClassifier` before and after PCA with 95% explained variance. PCA slowed down and hurt the Random Forest but sped up the SGD classifier by roughly five times with a slight accuracy gain. I also visualized 5,000 images in two dimensions with t-SNE and compared it with PCA, LLE, MDS, and LDA, and found that t-SNE gave the clearest separation.<br>
6. **Project 6 – Chapter 10: Artificial Neural Networks**<br>
   A deep multilayer perceptron for MNIST, built in TensorFlow/Keras with a `Flatten` layer, two hidden `Dense` layers (300 and 100 units), and a 10-unit softmax output. I used an exponentially growing learning-rate callback to choose a learning rate, then trained with `EarlyStopping`, `ModelCheckpoint` and TensorBoard logging, reaching over 98% test accuracy according to the notebook. I also wrote explanations of the perceptron, the drawbacks of neural networks, and their business and technology applications.<br>
7. **Project 7 – Chapter 16: Natural Language Processing**<br>
   An SMS spam classifier trained on the `ucirvine/sms_spam` dataset. I preprocessed the messages (lowercasing, punctuation and stopword removal), converted them to Bag-of-Words features with `CountVectorizer`, and trained a small Keras neural network on them. I evaluated it with a classification report and confusion matrix, then added a Graphviz process flowchart and an interactive ipywidgets box for classifying custom messages.<br>

## Link to Project Notebooks

Link to the Project Notebooks:<br>
All completed project notebooks are organized in my Google Drive portfolio folder.

[View All Project Notebooks on Google Drive](YOUR_GOOGLE_DRIVE_LINK_HERE)




======================================================================================================


# Applied AI Solutions for Business and Technology<br>

**Ajay Kumar Cholker**<br>

---

## Reflection<br>

Throughout this course, I gained practical knowledge of Machine Learning, Artificial Intelligence, and Data Science by completing seven hands-on projects based on different chapters. These assignments helped me understand how machine learning algorithms work, how data is prepared for model development, and how AI techniques can be applied to solve real-world business and technology problems.

One of my major learnings was understanding the complete Machine Learning lifecycle, starting from data collection and exploration to data preprocessing, model development, training, evaluation, and optimization. I worked with Python libraries such as NumPy, Pandas, Matplotlib, and Scikit-learn to analyze datasets, prepare features, visualize patterns, and build machine learning models.

I explored several important machine learning techniques throughout the modules:

- **Machine Learning Fundamentals:** Learned the end-to-end machine learning workflow using a California housing dataset. Worked on data exploration, geographical visualization, correlation analysis, handling missing values, feature engineering, data transformation, and model preparation.
- **Classification:** Explored classification algorithms using the MNIST dataset. Learned how to evaluate model performance using confusion matrices, Precision, Recall, F1-score, and ROC AUC. Understood why accuracy alone may not be sufficient when working with imbalanced datasets.
- **Support Vector Machines:** Learned how SVM algorithms classify data using decision boundaries and different kernel functions. Worked with the Wine dataset to understand multiclass classification and explored the differences between LinearSVC and kernelized SVM.
- **Decision Trees:** Understood how Decision Tree algorithms make predictions using decision rules and feature-based splits. Explored concepts such as Gini impurity, tree depth, overfitting, and model complexity. Also studied practical applications such as customer churn prediction and fraud detection.
- **Dimensionality Reduction:** Explored Principal Component Analysis (PCA) and t-SNE to reduce the number of features while retaining meaningful information. Compared the impact of dimensionality reduction on model training time and performance using the MNIST dataset.
- **Artificial Neural Networks:** Learned the fundamentals of perceptrons and neural networks using TensorFlow and Keras. Worked with the MNIST dataset to understand neural network architecture, layers, activation functions, hyperparameter tuning, early stopping, and TensorBoard for monitoring model performance.
- **Natural Language Processing:** Developed an understanding of NLP through an SMS Spam Classification project. Learned text preprocessing, tokenization, lowercase conversion, punctuation removal, stopword removal, and Bag-of-Words representation using CountVectorizer. Applied a neural network model to classify messages into Ham and Spam categories.

### Technical Skills Developed

Through these assignments, I developed practical skills in:

- Python programming for machine learning and data analysis.
- Data preprocessing, cleaning, transformation, and feature engineering.
- Exploratory Data Analysis (EDA) and data visualization.
- Machine learning algorithms and classification techniques.
- Model training, testing, evaluation, and performance comparison.
- Understanding Precision, Recall, F1-score, confusion matrices, and ROC curves.
- Hyperparameter tuning and model optimization.
- Dimensionality reduction using PCA and t-SNE.
- Artificial Neural Networks using TensorFlow and Keras.
- Text preprocessing and Natural Language Processing.
- Debugging code and resolving implementation issues.
- Interpreting model outputs and drawing conclusions from experimental results.

### Application to Real-World Problems

These projects helped me understand how machine learning can be used in practical business and technology environments. For example, classification techniques can support spam detection and customer categorization, Decision Trees can assist with customer churn prediction and fraud detection, and Artificial Neural Networks can be applied to image recognition and prediction tasks.

Similarly, dimensionality reduction can help organizations process high-dimensional datasets more efficiently, while Natural Language Processing can support automated message classification and analysis of large amounts of textual information.

Overall, these assignments strengthened my analytical thinking, programming, and problem-solving abilities. They also helped me understand that building an effective machine learning solution involves more than selecting an algorithm. It requires understanding the dataset, preparing the input features, selecting suitable techniques, evaluating results, and continuously improving the model.

This course has provided me with a strong practical foundation in Machine Learning and AI and increased my confidence in exploring real-world machine learning applications.

---

## AI Statement<br>

Generative AI tools played a supporting role in my learning and development throughout these projects. I primarily used Gemini as an AI learning assistant to understand unfamiliar machine learning concepts, generate code snippets, troubleshoot programming errors, and debug issues encountered during implementation. During the Classification assignment, I used AI to understand evaluation concepts such as confusion matrices, Precision, Recall, F1-score, and ROC AUC, as well as to generate code for specific classification tasks. For the Support Vector Machines and Decision Trees assignments, I used Gemini for code generation, research, understanding implementation logic, and resolving coding errors. In the Dimensionality Reduction project, I used AI assistance to understand PCA, t-SNE, and interpret the experimental outputs. While working with Artificial Neural Networks, I used AI to understand unfamiliar code sections, debug errors, and visualize the neural network architecture. In the Natural Language Processing assignment, I used Gemini to understand the code logic, text-processing steps, and resolve implementation errors. I reviewed the explanations and applied the suggestions to improve my understanding of the concepts and complete the assignments. Overall, I used Generative AI as a supporting tool for learning, coding assistance, debugging, and problem-solving rather than relying on it as a replacement for my own understanding.

---

## Projects Completed in This Course:<br>

### Project 1 – Chapter 1: Machine Learning Review<br>

Worked on an end-to-end Machine Learning project using a California housing dataset. Explored data analysis, visualization, data cleaning, handling missing values, feature engineering, and data preparation for predictive modeling.

### Project 2 – Chapter 3: Classification<br>

Explored classification techniques using the MNIST handwritten digit dataset. Evaluated classification performance using confusion matrices, Precision, Recall, F1-score, and ROC AUC. Understood the importance of selecting appropriate evaluation metrics.

### Project 3 – Chapter 5: Support Vector Machines<br>

Implemented Support Vector Machine classification using the Wine dataset. Explored linear and kernel-based SVM approaches, multiclass classification, and the importance of visualizing predicted versus actual results.

### Project 4 – Chapter 6: Decision Trees<br>

Explored Decision Tree algorithms, decision boundaries, Gini impurity, tree depth, and overfitting. Studied how tree-based models can be used in business applications such as customer churn prediction and fraud detection.

### Project 5 – Chapter 8: Dimensionality Reduction<br>

Worked with dimensionality reduction techniques, including PCA and t-SNE, using the MNIST dataset. Compared model training time and performance before and after dimensionality reduction and explored visual representation of high-dimensional data.

### Project 6 – Chapter 10: Artificial Neural Networks<br>

Explored Artificial Neural Networks using TensorFlow and Keras. Worked on neural network architecture, perceptrons, training, hyperparameter tuning, early stopping, and TensorBoard for monitoring model performance.

### Project 7 – Chapter 16: Natural Language Processing<br>

Developed an SMS Spam Classification project using Natural Language Processing. Worked on text preprocessing, tokenization, Bag-of-Words representation, CountVectorizer, and neural network-based classification to distinguish between legitimate (Ham) and unwanted (Spam) messages.

---

## Link to the Project Notebooks:<br>

All seven completed project notebooks are organized in my Google Drive portfolio folder.

**Google Drive Portfolio:** 

[View Applied AI for Business – Project Notebooks](https://YOUR-GOOGLE-DRIVE-LINK-HERE)



===============================================================================================================================================



