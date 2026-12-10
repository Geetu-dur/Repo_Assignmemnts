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



# Applied AI Solutions for Business and Technology<br>

**Rama Vidyaranya Kolasani**<br>

## Reflection

This course took me from the overall structure of a machine learning project to classical models, a neural network, and a text classifier. In each project I worked with real code, and I came away understanding why each step exists and how it affects the results, beyond just how to run it.

**What I learned and the machine learning lifecycle.** The end-to-end California housing project laid out the lifecycle I used in every later assignment: get the data, explore it, prepare it, train and compare models, fine-tune them, and finally evaluate on a test set that was kept aside. I then applied the same cycle to very different data: MNIST digit images (Classification, Dimensionality Reduction, Neural Networks), wine chemistry (Support Vector Machines), a noisy synthetic moons dataset (Decision Trees), and SMS text messages (Natural Language Processing). Seeing the same process hold up across numbers, images, and text helped me understand the lifecycle as a general way of working.

**Data preprocessing, cleaning, and feature engineering.** In the housing project, I worked through median imputation, one-hot encoding of categorical data, feature scaling, custom transformers (including a KMeans-based cluster-similarity feature), and `ColumnTransformer` pipelines that tie these steps together. The SVM project showed me the effect of skipping a step: `LinearSVC` did not converge on the unscaled Wine data, even with `max_iter` raised to one million, and it converged once `StandardScaler` was added. In the NLP project, preprocessing meant lowercasing, removing punctuation and stopwords, and turning each message into word counts with `CountVectorizer`. For the neural network, I scaled MNIST pixel values to the 0–1 range and split off a validation set.

**Algorithms explored.** I implemented Linear Regression, Decision Tree and Random Forest regressors, and an SVR (housing); `SGDClassifier`, `DummyClassifier` and `RandomForestClassifier` (MNIST classification); `LinearSVC` and a kernelized `SVC` (Wine); a Decision Tree classifier and a 1,000-tree majority-vote forest (moons); PCA, t-SNE, LLE, MDS and LDA (dimensionality reduction); and feed-forward neural networks in Keras (MNIST digits and SMS spam).

**Training, testing, and evaluation.** The Classification project changed how I read accuracy. My digit "5" detector scored about 90%, but a dummy classifier did almost as well because most images are not a "5". The confusion matrix, precision, recall, F1-score, and ROC/AUC gave me a much clearer picture. When I repeated the analysis for the digit "3", I found high accuracy and precision but noticeably lower recall, which showed me the precision-recall trade-off in my own results. In the NLP project, I judged the spam classifier with a classification report, a confusion matrix, and a table comparing actual and predicted labels for individual messages.

**Model optimization and performance evaluation.** I used `GridSearchCV` to tune a Decision Tree's `max_leaf_nodes`, `max_depth` and `min_samples_split`, and `RandomizedSearchCV` to tune the SVM's `C` and `gamma` and the SVR in the housing exercises. In the neural network project, I used an exponentially growing learning rate to find where the loss started to shoot up, picked a rate below that point, and trained with early stopping, model checkpoints, and TensorBoard curves. Two results stayed with me. In the Decision Trees exercise, 1,000 weak trees trained on only 100 samples each were combined by majority vote, so I saw why ensembles work. In Dimensionality Reduction, PCA made a Random Forest slower and less accurate on MNIST but sped up an `SGDClassifier` by roughly five times, so a technique has to be tested on each model instead of being assumed to help.

**Python libraries, tools, and frameworks used.**

- pandas and NumPy for data handling and numerical operations
- Matplotlib and Seaborn for plots, decision boundaries, learning curves, and confusion matrices
- scikit-learn for pipelines, preprocessing, models, cross-validation, hyperparameter search, and metrics
- SciPy for probability distributions and majority-vote predictions
- TensorFlow/Keras and TensorBoard for building, training, and monitoring neural networks
- NLTK, Hugging Face `datasets`, and `CountVectorizer` for the text classification project
- Graphviz and ipywidgets for the process flowchart and the interactive SMS classifier

**Skills developed and real-world relevance.** Through hands-on implementation, I practiced building preprocessing pipelines, choosing evaluation metrics that fit the data, tuning models without fooling myself (the SVM notebook notes that heavy tuning can slightly overfit the cross-validation folds), and explaining results in plain language. The assignments also asked me to connect each method to practical uses: SVMs for customer classification and review sentiment, Decision Trees for employee attrition and network-security monitoring, and neural networks for demand forecasting and fraud detection. These are academic assignments, not professional work, but they give me a working foundation for tackling prediction, classification, and text problems in a business setting.

## AI Statement

I used Generative AI as a learning and debugging aid in these projects, and I name the tool only where my notebooks name it. In the Classification, Support Vector Machines, Decision Trees, and Natural Language Processing assignments, I used Gemini: in Classification, to help write and complete parts of the code, understand binary classification and how the model works, find the causes of errors, and interpret outputs; in Support Vector Machines, for code generation and for solving and debugging errors; in Decision Trees, to research and understand the concepts and code, troubleshoot and debug, and find solutions to programming problems; and in Natural Language Processing, to understand the Python code and NLP concepts, errors, preprocessing methods, and how the neural network works. In the Dimensionality Reduction and Artificial Neural Networks assignments, my notebooks refer only to "AI" or "AI tools" without naming one, so I keep that general wording: in Dimensionality Reduction, AI helped me understand the main ideas, how the techniques differ, and the code and results, and in Artificial Neural Networks, it helped me debug, fix code errors, understand the purpose of the code, and visualize how the network's layers connect. My Machine Learning Review notebook does not contain an AI statement, so I make no claim about AI use there. I treated AI as a support tool for understanding and troubleshooting, not a replacement for working through the assignments myself.

## Projects Completed in This Course

1. **Project 1 – Chapter 1: Machine Learning Review**<br>
   An end-to-end regression project on the California housing dataset, covering data exploration and visualization, a train/test split, imputation, one-hot encoding, scaling, custom transformers, and full preprocessing pipelines. Linear Regression, Decision Tree, and Random Forest models were compared with cross-validation, tuned with grid and randomized search, and evaluated on a test set. The exercises added an SVR with hyperparameter search, feature selection with `SelectFromModel`, a custom KNN-based transformer, and a from-scratch `StandardScaler` clone.<br>
2. **Project 2 – Chapter 3: Classification**<br>
   A binary classifier for the MNIST handwritten digits that detects the digit "5" with `SGDClassifier`, compared with a `DummyClassifier` baseline and a `RandomForestClassifier`. I evaluated it with cross-validation, confusion matrices, precision, recall, F1-score, threshold trade-offs, and ROC/AUC. I then repeated the full analysis for the digit "3", which taught me why accuracy alone can mislead when classes are imbalanced.<br>
3. **Project 3 – Chapter 5: Support Vector Machines**<br>
   A multiclass classifier for scikit-learn's Wine dataset (178 samples, 13 chemical features, 3 cultivators), starting with `LinearSVC`. It failed to converge until I standardized the features, which raised cross-validated accuracy from about 91% to about 97.7%. I then tuned a kernelized `SVC` with `RandomizedSearchCV` over `C` and `gamma`, tested it on held-out data, and plotted actual versus predicted classes.<br>
4. **Project 4 – Chapter 6: Decision Trees**<br>
   A Decision Tree classifier for the synthetic moons dataset (10,000 samples with noise), tuned with `GridSearchCV`, which selected a maximum depth of 6 and 17 leaf nodes. I then trained 1,000 trees on random 100-instance subsets and combined their predictions by majority vote to build a Random Forest-style ensemble. The assignment also covered Gini impurity, overfitting, and business uses in human resources and cybersecurity.<br>
5. **Project 5 – Chapter 8: Dimensionality Reduction**<br>
   MNIST experiments comparing `RandomForestClassifier` and `SGDClassifier` before and after PCA that preserves 95% of the variance. PCA slowed down and hurt the Random Forest, but it sped up the SGD classifier by roughly five times with a slight performance gain. I also projected 5,000 images to two dimensions with t-SNE and compared the result with PCA, LLE, MDS, and LDA, where t-SNE gave the clearest clusters.<br>
6. **Project 6 – Chapter 10: Artificial Neural Networks**<br>
   A deep multilayer perceptron for MNIST in TensorFlow/Keras, with a `Flatten` layer, two ReLU hidden layers (300 and 100 units), and a 10-unit softmax output. I used an exponentially increasing learning-rate callback to select a learning rate, then trained with `EarlyStopping`, `ModelCheckpoint`, and TensorBoard logging, reaching over 98% accuracy according to the notebook. I also wrote about the perceptron, the limitations of neural networks, and their business and technology applications.<br>
7. **Project 7 – Chapter 16: Natural Language Processing**<br>
   An SMS spam classifier trained on the `ucirvine/sms_spam` dataset from the Hugging Face Hub. I cleaned the messages (lowercasing, punctuation and stopword removal), converted them to Bag-of-Words features with `CountVectorizer`, and trained a Keras network with dropout layers. I evaluated it with a classification report and confusion matrix, then added a Graphviz process flowchart and an interactive ipywidgets box for classifying new messages.<br>

## Link to the Project Notebooks:<br>

All completed project notebooks are organized in my Google Drive portfolio folder.

[View All Project Notebooks on Google Drive](https://YOUR-GOOGLE-DRIVE-LINK-HERE)



========================================================================================================================================


# Applied AI Solutions for Business and Technology<br>

**Student Name: Rashmitha Rasuri**<br>
**University: Southwest Baptist University**<br>
**Course: CIS 5523 - Applied AI Solutions for Business and Technology**<br>

---

## Reflection<br>

Across these seven projects, I learned how a machine learning project runs from start to finish: preparing the data, training a model, tuning it, and judging it on data it has not seen. The California housing project introduced this workflow, and I then applied it to handwritten digits, wine chemistry, a synthetic moons dataset and SMS text messages.<br>

In Classification, my digit "5" detector reached about 90% accuracy, but a dummy classifier scored almost the same because the classes were imbalanced. The digit "3" model had high precision (0.9111) but lower recall (0.6554), which taught me to rely on the confusion matrix, F1-score and ROC/AUC and not on accuracy alone. In Support Vector Machines, LinearSVC would not converge on the Wine data until I scaled the features, and a tuned kernelized SVC then scored about 97.8% on the test set.<br>

In Decision Trees, GridSearchCV chose a tree with a maximum depth of 6 and 17 leaf nodes, and I combined 1,000 small trees by majority vote. In Dimensionality Reduction, PCA slowed down and hurt a Random Forest but sped up an SGDClassifier by roughly five times, and t-SNE gave the clearest 2D view of MNIST. In Artificial Neural Networks, I trained a Keras network using a learning-rate search, early stopping, checkpoints and TensorBoard, and in Natural Language Processing I built an SMS spam classifier with Bag-of-Words features.<br>

These projects built my skills in data preprocessing, model tuning, model evaluation and visualization, and in explaining results clearly. They are academic assignments, but they gave me practice with the steps real projects depend on, and my notebooks connected the methods to business uses such as fraud detection, image recognition, marketing, IT support, demand forecasting and spam filtering.<br>

## AI Statement<br>

I used Gemini as a supporting tool in four projects. In Classification, it helped me generate and modify parts of the code, understand binary classification and model evaluation, and debug errors. In Support Vector Machines, I used it to generate code and to solve and debug errors. In Decision Trees, I used it to research topics, understand the code, and fix, run and debug it. In Natural Language Processing, I used it to explain unfamiliar Python functions and NLP concepts, to understand errors, and to follow the code step by step. In Dimensionality Reduction and Artificial Neural Networks, my notebooks refer only to "AI" or "AI tools" without naming one: in Dimensionality Reduction, AI helped me learn the differences between PCA and t-SNE and understand the code and outputs, and in Artificial Neural Networks, it helped me debug, resolve execution errors, understand the code, learn how the Keras model is organized and visualize the network. My Machine Learning Review notebook has no AI statement, so I make no claim about AI use there. I used AI to learn and troubleshoot and not to replace my own understanding.<br>

## Projects Completed in This Course<br>

### Project 1 Chapter 1: Machine Learning Review<br>

An end-to-end regression workflow on the California housing dataset, covering data exploration, preprocessing pipelines, model comparison with cross-validation, hyperparameter search and a final test-set evaluation.<br>

### Project 2 Chapter 3: Classification<br>

Built MNIST digit classifiers for the digits "5" and "3" with SGDClassifier, evaluated with confusion matrices, precision, recall, F1-score and ROC/AUC, and learned why accuracy can mislead on imbalanced data.<br>

### Project 3 Chapter 5: Support Vector Machines<br>

Trained LinearSVC and kernelized SVC models on the Wine dataset, fixed non-convergence by scaling the features, and tuned C and gamma with RandomizedSearchCV.<br>

### Project 4 Chapter 6: Decision Trees<br>

Tuned a Decision Tree on the moons dataset with GridSearchCV and built a 1,000-tree majority-vote forest, while studying overfitting and business uses of Decision Trees.<br>

### Project 5 Chapter 8: Dimensionality Reduction<br>

Compared Random Forest and SGDClassifier training on MNIST with and without PCA, and visualized the digits in two dimensions with t-SNE against PCA, LLE, MDS and LDA.<br>

### Project 6 Chapter 10: Artificial Neural Networks<br>

Built and trained a deep neural network on MNIST in TensorFlow/Keras using a learning-rate search, early stopping, model checkpoints and TensorBoard, and wrote about the perceptron, the drawbacks of neural networks and their applications.<br>

### Project 7 Chapter 16: Natural Language Processing<br>

Created an SMS spam classifier by cleaning text, applying Bag-of-Words with CountVectorizer and training a Keras network, then evaluated it and added a Graphviz flowchart and an interactive classifier.<br>

## Technologies and Tools Used<br>

- Python<br>
- Jupyter Notebook<br>
- NumPy and pandas<br>
- Matplotlib and Seaborn<br>
- scikit-learn and SciPy<br>
- TensorFlow / Keras and TensorBoard<br>
- NLTK and Hugging Face datasets<br>
- Graphviz and ipywidgets<br>
- GitHub<br>

## Link to the Project Notebooks:<br>

All my completed project notebooks are organized in my Google Drive portfolio folder.<br>

[Link to Project on Google](https:// put the public link from Google drive here )<br>

---

## Conclusion<br>

Completing these seven projects helped me connect machine learning theory with hands-on practice, one technique at a time. I look forward to applying these skills to future projects and real-world problems.<br>

**Thank you for visiting my portfolio!**<br>



==============================================================================================================================================================

# Applied AI Solutions for Business and Technology<br>

**Ravali Gangadi**<br>
Southwest Baptist University<br>
CIS 5523 - Applied AI Solutions for Business and Technology<br>

---

## Reflection<br>

**What I learned across all modules**<br>
In this course I completed seven projects that took me from the basics of machine learning to neural networks and natural language processing. I started with a review of machine learning concepts and an end-to-end project, then moved on to classification with MNIST, Support Vector Machines on the Wine dataset, Decision Trees, Dimensionality Reduction with PCA and t-SNE, Artificial Neural Networks with Keras, and an NLP project that classifies SMS messages as spam or ham.<br>
One of my biggest lessons came from the classification project. The model for digit 5 reached about 90% accuracy, but a dummy classifier could get almost the same score because the classes are imbalanced. For digit 3, the precision (0.9111), recall (0.6554), F1-score (0.7624), and ROC-AUC (0.9599) gave me a much clearer picture of how the model really performed.<br>
I also learned that overfitting is a real concern. Decision Trees can memorize training data, and neural networks can overfit when they are not designed or trained properly.<br>

**Skills I developed**<br>
- Data preprocessing: cleaning data, handling missing values, encoding, feature scaling, and building pipelines. For text, I cleaned messages by lowercasing, removing punctuation and stopwords, and converting them to numbers with Bag-of-Words.<br>
- Model training and evaluation: cross-validation, confusion matrix, precision, recall, F1-score, and ROC-AUC.<br>
- Model tuning: Grid Search and Randomized Search, tuning C and gamma for the SVM, and controlling tree size in Decision Trees.<br>
- Visualization: plotting results with Matplotlib, visualizing PCA and t-SNE projections, and comparing predicted and actual results.<br>
- Tools: Python, NumPy, Pandas, Matplotlib, Scikit-learn, and TensorFlow/Keras.<br>

**How these projects prepare me for real-world ML tasks**<br>
These projects gave me practice with the full workflow of a machine learning task: understanding the data, preparing it, choosing a model, training it, tuning it, and judging the results with suitable metrics. The topics connect to real uses such as fraud detection, loan approval, healthcare diagnosis support, and spam filtering. My NLP spam classifier reached about 98.4% test accuracy, and my neural network reached about 97.9% on the MNIST test data, so I now have hands-on experience building models that give useful results on real datasets.<br>

## AI Statement<br>

I used Generative AI tools, mainly Gemini, as a learning assistant during these projects. I used it to understand the assignment instructions, to understand the code and the concepts behind it, and to get help with parts of the Python code. When I ran into errors, I used it to debug them and find possible fixes. It also helped me understand the outputs and evaluation metrics when I was not sure what the results meant, and in the neural network project it helped me visualize the model so I could understand its structure better. I read the explanations, ran the code myself, checked the results, and made changes where they were needed. I wrote my own answers and reflections for each assignment, and I am responsible for the work I submitted.<br>

## Projects Completed in This Course<br>

**Project 1 Chapter 1: Machine Learning Review**<br>
I reviewed the fundamentals of machine learning and worked through an end-to-end machine learning project on housing data. This covered exploring and visualizing the data, preparing it with pipelines, training several models, comparing them with cross-validation, and fine-tuning the best one with Grid Search and Randomized Search.<br>

**Project 2 Chapter 3: Classification**<br>
I trained binary classifiers on the MNIST dataset for the digits 5 and 3 and measured them with cross-validation, the confusion matrix, precision, recall, F1-score, and the ROC curve.<br>

**Project 3 Chapter 5: Support Vector Machines**<br>
I trained SVM models on the Wine dataset, compared LinearSVC with kernelized SVM, and tuned C and gamma with randomized search.<br>

**Project 4 Chapter 6: Decision Trees**<br>
I trained Decision Tree classifiers, looked at how they split the data, and wrote about overfitting and real-world uses such as loan approval and patient classification.<br>

**Project 5 Chapter 8: Dimensionality Reduction**<br>
I used PCA and t-SNE to reduce features and visualize high-dimensional data, and compared classifier performance before and after reducing the dimensions.<br>

**Project 6 Chapter 10: Artificial Neural Networks**<br>
I built and trained neural networks with Keras, evaluated them on test data, and wrote about how a perceptron works and the advantages and disadvantages of ANNs.<br>

**Project 7 Chapter 16: Natural Language Processing**<br>
I built an SMS spam classifier using text preprocessing, tokenization, Bag-of-Words with CountVectorizer, and a TensorFlow/Keras neural network, and tested it with an interactive interface.<br>

## Link to the Project Notebooks<br>

[Link to Project on Google](https://PASTE-PUBLIC-GOOGLE-DRIVE-LINK-HERE)<br>

---

## Conclusion<br>

Completing these seven projects was a valuable learning experience for me. Each assignment showed me a different machine learning technique, and doing the work myself helped me connect the theory from the chapters with real programming. I can now choose a suitable algorithm, prepare the data, train a model, and judge the results with metrics such as precision, recall, and F1-score along with accuracy.<br>
This course has increased my interest in Artificial Intelligence and how it can be used in business and technology. I look forward to using these skills in future projects and real-world work.<br>

**Thank you for visiting my AI for Business Learning Portfolio!**<br>

=======================================================================================================================================================


# Applied AI Solutions for Business and Technology<br>

**Sai Priya Guduru**<br>
Southwest Baptist University<br>
CIS 5523 - Applied AI Solutions for Business and Technology<br>

---

## Reflection<br>

**What I learned across all modules**<br>
In this course I completed seven projects that took me from the basics of machine learning to neural networks and natural language processing. I started with a review of machine learning concepts and an end-to-end project, then moved on to classification with the MNIST dataset, Support Vector Machines on the Wine dataset, Decision Trees, Dimensionality Reduction, Artificial Neural Networks with Keras, and an NLP project that classifies SMS messages as spam or ham.<br>
The classification project taught me that evaluating a model takes more than checking its accuracy. The classifier for digit 5 reached about 90% accuracy, but the classes were imbalanced and a dummy classifier could score almost the same. For digit 3, the accuracy was 0.9583, and looking at precision (0.9111), recall (0.6554), F1-score (0.7624), and ROC-AUC (0.9599) gave me a better picture of how the model performed.<br>
In the SVM project I saw how much preprocessing and hyperparameter tuning matter. LinearSVC scored about 91% on the raw data and about 97.7% after I scaled the features with StandardScaler. The default kernelized SVM scored about 97.0% in cross-validation, and after tuning C and gamma with RandomizedSearchCV the model reached about 97.8% on the test set. In the Decision Trees project I learned about overfitting and trained a forest of 1,000 trees on small subsets, using majority voting to get a slightly better result than a single tree. In Dimensionality Reduction I compared PCA, LLE, MDS, LDA, and t-SNE, and t-SNE gave the clearest visualization of the MNIST digits.<br>

**Skills I developed**<br>
- Data preprocessing: feature scaling, pipelines, and cleaning text by lowercasing and removing punctuation and stopwords before converting it to numbers with Bag-of-Words.<br>
- Model training and evaluation: cross-validation, confusion matrix, precision, recall, F1-score, ROC-AUC, and test set accuracy.<br>
- Model tuning: RandomizedSearchCV for the SVM, hyperparameter search for Decision Trees, and learning rate search, early stopping, and TensorBoard for neural networks.<br>
- Visualization: plotting results with Matplotlib, visualizing dimensionality reduction results, and comparing predicted and actual results.<br>
- Tools: Python, NumPy, Pandas, Matplotlib, Scikit-learn, and TensorFlow/Keras.<br>

**How these projects prepare me for real-world ML tasks**<br>
These projects gave me practice with the full workflow of a machine learning task: understanding the data, preparing it, choosing a model, training it, tuning it, and judging the results with suitable metrics. The topics connect to real uses such as fraud detection, credit scoring, medical diagnosis support, and spam filtering. My NLP spam classifier reached about 98.1% test accuracy and my neural network reached about 97.5% on the test data, so I have hands-on experience building models that give useful results on real datasets.<br>

## AI Statement<br>

I used Generative AI tools, mainly Gemini, as a learning and coding support tool during these projects. I used it to understand the assignment instructions, to research and understand the code, and to clarify concepts such as classification metrics, SVM kernels, PCA and t-SNE, neural networks, and text preprocessing. When I ran into errors, I used it to debug the code and find possible fixes, and it also helped me understand confusing outputs. In the neural network project I used it to visualize the network architecture. I reviewed the explanations, ran and tested the code myself, and made changes where they were needed. I wrote my own answers and reflections for each assignment, and I am responsible for the work I submitted.<br>

## Projects Completed in This Course<br>

**Project 1 Chapter 1: Machine Learning Review**<br>
I reviewed the fundamentals of machine learning and worked through an end-to-end machine learning project on housing data. This covered exploring and visualizing the data, preparing it with pipelines, training several models, comparing them with cross-validation, and fine-tuning the best one with Grid Search and Randomized Search.<br>

**Project 2 Chapter 3: Classification**<br>
I trained binary classifiers on the MNIST dataset for the digits 5 and 3 and measured them with cross-validation, the confusion matrix, precision, recall, F1-score, and the ROC curve.<br>

**Project 3 Chapter 5: Support Vector Machines**<br>
I trained SVM models on the Wine dataset, compared LinearSVC with kernelized SVM, and tuned C and gamma with randomized search to reach about 97.8% test accuracy.<br>

**Project 4 Chapter 6: Decision Trees**<br>
I trained Decision Tree classifiers, tuned their hyperparameters, and built a Random Forest by hand from 1,000 trees using majority voting. I also wrote about overfitting and real-world uses such as credit scoring and medical diagnosis.<br>

**Project 5 Chapter 8: Dimensionality Reduction**<br>
I used PCA, LLE, MDS, LDA, and t-SNE on MNIST images to reduce features and visualize the data, and compared classifier performance before and after reducing the dimensions.<br>

**Project 6 Chapter 10: Artificial Neural Networks**<br>
I built and trained neural networks with Keras, found a good learning rate, used early stopping and TensorBoard, and wrote about how a perceptron works and the advantages and disadvantages of ANNs.<br>

**Project 7 Chapter 16: Natural Language Processing**<br>
I built an SMS spam classifier using text preprocessing, tokenization, Bag-of-Words with CountVectorizer, and a TensorFlow/Keras neural network that reached about 98.1% test accuracy. I also made a flowchart of the process and an interactive interface for testing messages.<br>

## Link to the Project Notebooks<br>

[Link to Project on Google](https://PASTE-PUBLIC-GOOGLE-DRIVE-LINK-HERE)<br>

---

## Conclusion<br>

Completing these seven projects was a valuable learning experience for me. Each assignment showed me a different machine learning technique, and doing the work myself helped me connect the theory from the chapters with real programming. I can now choose a suitable algorithm, prepare the data, train a model, and judge the results with metrics such as precision, recall, and F1-score along with accuracy.<br>
This course has increased my interest in Artificial Intelligence and how it can be used in business and technology. I look forward to using these skills in future projects and real-world work.<br>

**Thank you for visiting my AI for Business Learning Portfolio!**<br>
