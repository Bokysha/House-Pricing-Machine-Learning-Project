# House pricing prediction project

This repository contains the complete process of data analysis and machine learning modeling aimed at predicting real estate prices based on their features. For better clarity and organization, the project is divided into two logical parts, represented by two Jupyter notebooks.

### First notebook: Data analysis and preparation

The first part of the project focuses on understanding the dataset and preparing it for the modeling phase. It begins with loading the data and performing an initial review of its structure, variable types, and basic statistical indicators.

Through exploratory data analysis, the distribution of the target variable, namely property prices, is examined along with the relationships between individual features and the price itself. Special attention is paid to correlation analysis in order to identify the factors that have the greatest impact on price formation.

Following the analysis, a data cleaning process is carried out. This includes identifying and properly handling missing values, as well as checking and treating extreme values that could negatively affect the performance of future models. In the final stage of this part, variables are prepared for machine learning by encoding categorical variables into numerical form, creating or transforming additional features, and scaling numerical data where necessary.

### Second notebook: Modeling and evaluation

The second part of the project uses the prepared data from the previous phase to develop and compare different regression models. The data is first split into training and testing sets to ensure an objective evaluation of model performance on unseen data.

The modeling process starts with training a baseline model to establish a reference point for further work. Afterward, more advanced machine learning algorithms tailored for regression tasks are trained and tested. For the most promising models, hyperparameter tuning is performed with the goal of achieving higher accuracy and reducing prediction error.

The final evaluation of model performance is conducted using standard regression metrics, including root mean squared error, mean absolute error, and the coefficient of determination. Finally, a feature importance analysis is performed to determine which factors the selected model relies on most when making predictions, accompanied by a comparison between predicted and actual price values.
