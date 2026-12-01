### Predicting Cell Life Cycles using an Optimized Deep Neural Network
This project develops and evaluates a fully connected deep neural network to predict key bioprocess performance indicators using experimental cell growth data. The model uses seven input variables: temperature, pH, glucose, glutamine, lactate, ammonia, and viable cell density (VCD) to predict specific growth rate, specific death rate, and specific production rate. Hyperparameter optimization and cross-validation are used to identify an effective network architecture and evaluate predictive performance. The optimized neural network is compared against polynomial regression to assess prediction accuracy and computational efficiency. The overall objective is to investigate the application of machine learning to bioprocess modelling and optimization.
      
## Highlights
- Developed a fully connected neural network to predict specific cell growth, death, and production rates from seven bioprocess variables. 
- Optimized five neural network hyperparameters using a grid search of 72 configurations. 
- Evaluated model performance using four-fold cross-validation and NRMSE. 
- Investigated the influence of individual hyperparameters on prediction accuracy using three-fold cross-validation. 
- Compared the optimized neural network against polynomial regression to assess predictive accuracy and computational efficiency.

## Environment 
- Python: 3.14.7
- NumPy: 2.5.2
- Pandas: 3.0.5 
- Matplotlib: 3.11.0 
- Scikit-learn: 1.9.0
- Torch: 2.13.0


    
## Code Design
### Workflow 
For the creation of the optimized neural network capable of predicting cell growth, death, and production based on various input features, several steps must be undertaken. An initial set of optimal hyperparameters is chosen and then cross-validated; next, the impacts of the individual hyperparameters are assessed, and finally, the fully connected optimized neural network is compared to a polynomial model. 

Several classes and functions are imported throughout the execution of the code. During the production of the optimized neural network as well as the cross-validation, the class FullyConnectedNeuralNetwork is called to load, split, prepare, and train the data, as well as to build, evaluate, and cross-validate the model within the Main.py file. During the comparison to a polynomial model, PolynomialRegression is called to use a machine learning pipeline; this simplifies the code by organizing the preprocessing and feature engineering steps. This pipeline uses the following structure: the data is split, the pipeline objects are instantiated, the target values are predicted, and the evaluation metrics are calculated. 

Calling classes from the src file folder allows for a more organized code; the classes act as a blueprint for Main.Py and is a way for the system to be represented as methods and behaviour. 

### Data Loading
The data was imported using pd.read_csv, which loads the provided CSV data file into a two-dimensional Pandas DataFrame, and os.path.join, which combines the file directory into a single path. The features and targets are separated based on their position in the dataset. The CSV file contains data for cell cultures. The first three columns are the target values, which are the specific cell growth, death, and production rates, respectively. The subsequent columns are the input features, comprised of temperature [°C], pH, glucose [mM], glutamine [mM], lactate [mM], ammonia [mM], and viable cell density (VCD) [cells/mL]. The target and feature columns are then converted to NumPy and Tensor arrays so that they can be interpreted by the deep- and machine-learning model libraries. Data is loaded in both the Main.py and Classes.py files. 

### Preprocessing
Each sub-section of the workflow undergoes different preprocessing steps. Preprocessing is important because it prepares the data into a form that can be used for training and optimization. Preprocessing contributes to the workflow by separating the data such that the model is trained and tested on different subsets of the data. If data were to leak across the training and validation sets, the performance of the model could not truly be tested and it would have the potential to be overfit. 

**Model Optimization**

For the initial model optimization, a train_test_split approach is utilized to simplify the code and its execution, ultimately reducing computational resources. The data is first split into its development and testing sets. The development set is then split further into training and validation sets to evaluate the model losses during hyperparameter searching at each epoch. Both of these splits use the train_test_split function. The development set accounts for 80% of the total dataset, while the testing set accounts for the remaining 20%. The development set is split such that training accounts for 80% and validation the other 20%. To ensure replicability when the code is rerun, random_state=0 is chosen.

**FullyConnectedNeuralNetwork Class**

Within the FullyConnectedNeuralNetwork Class, the data is split using the train_test_split function. Next, StandardScaler is implemented to fit to the training data to learn and store the means and standard deviations. StandardScaler is then used to transform the training and validation set using data learned from the training data previously. 

StandardScaler is particularly useful for the dataset, as the input and output features have different scales (e.g., glucose concentration is given in mM, whereas VCD is in cells/mL); if the data were to not be standardized, features with larger magnitudes would have a disproportionate effect on the model development, and the loss function could have a bias towards features with a larger scale. The Numpy arrays are then transformed using the torch function to create Tensor arrays. This is important because Tensors are equivalent to Numpy arrays and allow for the automatic computation of gradients. 

### Feature Engineering
Within the framework of the neural network, feature engineering is not necessarily implemented; instead, the model learns the relationship between the features and targets by pairing linear models with non-linear activation functions. 

From the pipeline, PolynomialFeatures generates the independent and interactive terms between the input variables, allowing for the capture of combined and non-linear effects in the model.

### Model Training
The neural network model is trained using the AdamW optimizer with fitted parameters (weights, bias); AdamW iteratively reduces the loss function by finding the optimal weights, which is given in the following equation: 

$$
L = \frac{1}{nq}\sum_{i=1}^{n}\sum_{j=1}^{q}(y_ij-\hat{y}_ij)^2
$$

The AdamW optimizer is instantiated when the FullyConnectedNeuralNetwork is called and used within the Main.py file. 

During training, the training set is split into mini batches, defined by the batch size. AdamW optimization is undergone incrementally over the mini batches as many times as specified by the number of epochs. Throughout the optimization, the samples are shuffled in the training set, the set is split into B groups of mini batches. The DataLoader function shuffles and batches the training dataset. The weights are updated as such: 

$$
m_i \gets \beta_1 m_{i}+(1-\beta_1)\frac{\partial L}{\partial w_i}
$$


$$
v_i \gets \beta_2 v_{i}+(1-\beta_2)\left(\frac{\partial L}{\partial w_i}\right)^2
$$

$$
w_{i,t} \gets w_{i}
-\eta\left[
\frac{
\frac{m_{i}}{1-\beta_1^t}
}{
\sqrt{\frac{v_{i}}{1-\beta_2^t}}+\epsilon
}\right]
-\eta \lambda w_{i}
$$

where $m_i$ and $v_i$ are the running averages of the gradient, $\frac{\partial L}{\partial w_i}$, and $\left(\frac{\partial L}{\partial w_i}\right)^2$, respectively; $t$ is the iteration number; $\eta$ is the learning rate; $\lambda$ is the weight decay; $\beta_1$ and $\beta_2$ are the decay factors; and $\epsilon$ is a small constant used to prevent division by zero (default value: $\epsilon=10^{-8}$).

Training of the neural network uses the general form: a for loop is used to repeat the training loop as many times as specified in the number of epochs. The loss is calculated for the training and validation sets at each epoch; if the validation loss is the lowest observed up to that point, the model parameters are saved. Once all epochs have been completed, the model parameters corresponding to the lowest validation loss are restored to improve generalization and mitigate overfitting. The train_interaction function switches the neural network to training mode so that only the required components are active. Each batch is looped over dataloader_train, where a prediction is made, the loss is calculated, the gradient is calculated (using loss_batch.backward), the weights are updated (using optimizer.step), and the gradient is reset (using optimizer.zero_grad). The neural network is switched to evaluation mode, to ensure only the required components are active; a prediction is made with the validation set, the loss is calculated and converted to a float value. For the prediction, the input is standardized and converted to a tensor, the model is switched to evaluation mode, the prediction is made and converted to an array, and then the standardization is inverted for the output, such that the raw values are returned. 

For the initial optimization, a predetermined hyperparameter search space is investigated such that every combination of hyperparameters is evaluated using ParameterGrid. ParameterGrid allows for GridSearchCV behaviour even though a train_validation split is used at this stage; the best model configuration is found by initializing the FullyConnectedNeuralNetwork class to train and assess each option of hyperparameters. 

Next, four-fold cross-validation is executed using the cross_validate_model function. Plots for each fold are generated to evaluate the training and validation losses against the number of epochs; this ensures the model has sufficient opportunity to converge. 

After the development of the optimized neural network, the model's hyperparameters are evaluated using sensitivity analysis. 5 levels are chosen for each hyperparameter (i.e., hidden layers architecture, activation function, learning rate, batch size, and weight decay). The optimal hyperparameter is used first; the FullyConnectedNeuralNetwork loops through the other four levels, while keeping the other hyperparameters constant. 

Finally, the optimal model is evaluated against a comparable polynomial model. To do so, the PolynomialRegression class is instantiated within Main.py. The polynomial model evaluates 3 degrees. GridSearchCV finds the model's best hyperparameters and model.fit trains the model using the process data. 

To determine the evaluation metrics throughout the execution of the code, the function calculate_metrics is called from the src file folder; this function calculates the RMSE, the NRMSE, and the iterquartile range (IQR). To evaluate the neural network against the polynomial regression, perf_counter is employed to count the number of seconds for training time for both the neural network and the polynomial regression. 

## Analysis
The optimal model was found to have the following hyperparameters:
- the hidden layers architecture had 6 hidden layers of the form (8, 16, 32, 16, 8, 4)
- the activation function was the hyperbolic tangent function
- the learning rate was 0.001
- the batch size was 64
- the weight decay was 0.0

In determining the optimal values, a train-test split was utilized, rather than cross-validation. 400 epochs were used for training; 400 epochs provided a sufficiently high upper bound for the initial search, while not being so high that the model was overfitting and substantially increasing computation time. 
Within the search space, param_grid, several combinations were tested. 
- The hidden layers architecture initially searched (5,), (6, 5, 4), (8, 16, 32, 16, 8, 4). The number of neurons in each layer was kept relatively similar to the number of inputs and outputs. The total number of inputs and outputs was 10 (7 features/inputs and 3 targets/outputs). The tuple (5,) took the mean of the inputs and outputs and provided a small and simple starting point; (6, 5, 4) sequentially decreased the number of neurons within the hidden layers; (8, 16, 32, 16, 8, 4) was a deeper network that both increases and decreases the number of neurons.
- The tanh and ReLU functions were initially tested. The tanh function is generally easier to train models when compared to the sigmoid function, but has a vanishing gradient (i.e., when large positive or negative values are input, the gradient vanishes and hinders the process of training the model). This is because the tanh function produces zero-centred output values at between -1 and 1. The ReLU function does not have a vanishing gradient with positive inputs and is computationally efficient. By using both functions, we can compare the advantages and limitations of each, to help support the final choice within our neural network.
- The learning rates used in this section were 0.0001, 0.001, and 0.01. When learning rates are too small, many updates are required before the minimum point is reached. Conversely, when the learning rate is too high, drastic updates are undergone, which can lead to divergent behaviour. The optimal learning rate will swiftly reach the minimum point. The values used provided a good starting point, exploring smaller, larger, and intermediate values.
- The explored batch sizes were 64 and 256. When choosing a batch size, consideration must be made to the computational efficiency, gradient noise, convergence speed, and generalization. Smaller batch sizes can have higher levels of noise which can help the optimizer escape poor local minima and improve generalization. Larger batch sizes are more accurate in terms of gradient estimates, but can converge to solutions that generalize less well and often require different learning rates. Therefore, both a smaller and larger batch size were chosen.
- The weight decays that were searched were 0 and 0.01. These values explore zero decay and non-zero decay to investigate their impacts on the weights of the model. Weight decay reduces the risk of having extreme weights, in turn reducing the risk of overfitting.

In total, 72 combinations of hyperparameters were tested. 3 hidden layer architectures, 2 activation functions, 3 learning rates, 2 batch sizes, and 2 weight decays were tested. This distribution allowed for a fairly representative search, with computational efficiency still in mind.

The final set of optimal hyperparameters was chosen as it provided the lowest normalized root-mean-square error (NRMSE) across all three output variables. The standardization of the NRMSE allows for normalization of the targets to the interquartile range of the test data, in order to allow for a representative comparison across the different output scales and magnitudes.  
 
### Cross-Validation
A 4-fold cross-validation was performed on the optimal network, using the hyperparameter values from the previous section. Cross-validation allows for the robust evaluation of the model's performance across multiple partitions, reducing the evaluation metrics' (i.e., RMSE and NRMSE) dependence on any single split. The means and standard deviations of the RMSE and NRMSE for each target variable are calculated. A summary of the results are shown in Table 1.
 
#### Table 1: Summary of Means and Standard Deviations for Specific Growth, Death, and Production Rates

|Target       |RMSE                   |RMSE              |NRMSE               |NRMSE              |
|-------------|-----------------------|------------------|--------------------|-------------------|
|             |mean                   |std               |mean                |std                |
|Specific Death Rate [d^-1]|0.0032261134727902883  |2.7360070103441405e-05|0.2871068756391156  |0.01032028550974257|
|Specific Growth Rate [d^-1]|0.026667053472891937   |0.00024783655944829924|0.40134696766129696 |0.014838797955508737|
|Specific Production Rate [pg cell^-1 d^-1]|2.453143526466813      |0.004165959471463282|0.46560332831397333 |0.013737384391579111|


To ensure the number of epochs was sufficient, we can visualize the 4-fold cross validation, as in Figure 1.

<img width="1200" height="800" alt="image" src="https://github.com/user-attachments/assets/c7861cee-8ec7-43da-af13-ef6060c03cfc" />

#### Figure 1: Training and validation loss over 400 epochs for each of the four folds during 4-fold cross-validation of the optimized neural network.

As seen, the loss converges after approximately 100 epochs for each cross-validation fold. Thus, we can conclude that the model had sufficient time to converge within the 400-epoch specification, and increasing this number any further would be unlikely to provide any significant benefit. 

### Influence of Hyperparameters 
To understand the impact of each individual hyperparameter, the optimized neural network is used as the baseline; each hyperparameter is changed individually while all other values are held constant. 3-fold cross-validation is used to reduce computation time. The means and standard deviations for the RMSE and NRMSE are computed for each hyperparameter. 

**Hidden Layers**
To examine the influence of the hidden layers on model error, the optimal architecture alongside 2 less complex and 2 more complex architectures are tested. The results are shown in Table 2. 

#### Table 2: Summary of Means and Standard Deviations of RMSE and NRMSE for Hidden Layer Architectures of Varying Complexity

|Parameter    |Value                  |Mean RMSE         |Std RMSE            |Mean NRMSE         |Std NRMSE           |
|-------------|-----------------------|------------------|--------------------|-------------------|--------------------|
|hidden_layers|(4, 8, 16, 8, 4, 2)    |1.0788685781493896|0.16702347797306313 |0.49581004712358917|0.08002573661021435 |
|hidden_layers|(6, 12, 24, 12, 6, 3)  |0.8384787311974974|0.018717777710998956|0.39243463169325404|0.01671818277828097 |
|hidden_layers|(8, 16, 32, 16, 8, 4)  |0.8301625034321937|0.008692520685285648|0.3848911755759455 |0.0123013310037532  |
|hidden_layers|(10, 20, 40, 20, 10, 5)|0.8330192156804808|0.006255700684871613|0.38518902976727176|0.012447381926708759|
|hidden_layers|(12, 24, 48, 24, 12, 6)|0.842320207365558 |0.006335436233308696|0.38954995679739896|0.013312848254386347|

As seen, the mean RMSE and NRMSE as well as the standard deviation of the NRMSE reach their minimum at the optimal hidden layers architecture. The standard deviation of the RMSE is at a minimum at the 4th most complex hidden layer architecture. Thus, we can confirm that the optimal chosen architecture is complex enough to generally provide the lowest error in terms of our evaluation metrics. Increasing the complexity beyond this does not prove to be significantly beneficial. 

**Activation**
In inspecting the effects of the activation function, four different activation functions are compared to one another: the sigmoid function, the hyperbolic tangent (tanh) function, the rectified linear unit (ReLU) function, and the leaky ReLU function. Summary statistics for each function are shown in the following table. 

#### Table 3: Summary of Means and Standard Deviations of RMSE and NRMSE for the Sigmoid, Tanh, ReLU, and LeakyReLU Activation Functions

|Parameter    |Value                  |Mean RMSE         |Std RMSE            |Mean NRMSE         |Std NRMSE           |
|-------------|-----------------------|------------------|--------------------|-------------------|--------------------|
|activation   |sigmoid                |0.9149184423522604|0.01007964203971543 |0.46489324051221614|0.01313671115743961 |
|activation   |tanh                   |0.8301625034321937|0.008692520685285648|0.3848911755759455 |0.0123013310037532  |
|activation   |ReLU                   |0.8537698166964272|0.011520569170311502|0.3950952709924483 |0.011245411086501178|
|activation   |leakyReLU              |0.8419953616802814|0.008538979377771127|0.39151198748449895|0.014054231357472783|

The tanh function produces the minimum mean RMSE and NRMSE, demonstrating that it provides the best predictions between the tested activation functions. The LeakyReLU function has the lowest standard deviation of the RMSE whereas the ReLU function has the lowest standard deviation of the NRMSE. Nevertheless, the results are comparable between the tanh, ReLU, and LeakyReLU activation functions. The tanh function is generally more computationally expensive than the ReLU and LeakyReLU functions. However, the improved prediction accuracy justified the choice of the tanh function as the model's optimal choice. 

**Learning Rate**
The impact of the learning rate was assessed using the optimal learning rate as well as 2 less complex and 2 more complex learning rates. The resulting evaluation metrics are given in Table 4. 

#### Table 4: Summary of Means and Standard Deviations of RMSE and NRMSE for Varied Learning Rates

|Parameter    |Value                  |Mean RMSE         |Std RMSE            |Mean NRMSE         |Std NRMSE           |
|-------------|-----------------------|------------------|--------------------|-------------------|--------------------|
|learning_rate|0.0001                 |0.8718008501626541|0.02420687146553957 |0.40828234878332187|0.01672067707532705 |
|learning_rate|0.0005                 |0.8329242399098211|0.014486950932482654|0.3864621314538766 |0.01401109586475799 |
|learning_rate|0.001                  |0.8301625034321937|0.008692520685285648|0.3848911755759455 |0.0123013310037532  |
|learning_rate|0.002                  |0.837024724688363 |0.009175022073819391|0.38809223133710646|0.012834237507298068|
|learning_rate|0.01                   |0.8671476939264675|0.012683827688719633|0.40349131604418015|0.01720719062887714 |

The optimized learning rate of 0.001 consistently produced the lowest mean and standard deviation RMSEs and NRMSEs. Both lower and higher learning rates provided increased error rates. Furthermore, to avoid overfitting and underfitting, the choice of 0.001 remains the best choice for the network. 

**Batch Size**

To test the impact of batch size on model error, increasing values were chosen and tested. The results are below, in Table 5. 

#### Table 5: Summary of Means and Standard Deviations of RMSE and NRMSE for Increasing Batch Sizes

|Parameter    |Value                  |Mean RMSE         |Std RMSE            |Mean NRMSE         |Std NRMSE           |
|-------------|-----------------------|------------------|--------------------|-------------------|--------------------|
|batch_size   |16                     |0.837258654529848 |0.013135484130335372|0.38889055256095467|0.015106154801460594|
|batch_size   |32                     |0.8358007290867965|0.008140070538719183|0.38612703759036715|0.012784333163493233|
|batch_size   |64                     |0.8301625034321937|0.008692520685285648|0.3848911755759455 |0.0123013310037532  |
|batch_size   |128                    |0.8357417826304802|0.012944560662082225|0.3868721172769767 |0.012668644767355823|
|batch_size   |256                    |0.8376604253808949|0.012938589651861163|0.38868357552054306|0.013743642352504226|

The optimal batch size of 64 provides the lowest mean RMSE and NRMSE and standard deviation NRMSE. The error across all evaluation metrics for each tested batch size showed small differences, relative to the other hyperparameters, suggesting that batch size has a minimal impact on the accuracy of the neural network. 

**Weight Decay**

Finally, the impact of the weight decay is investigated and summarized in Table 6. 

#### Table 6: Summary of Means and Standard Deviations of RMSE and NRMSE for Increasing Weight Decay Values

|Parameter    |Value                  |Mean RMSE         |Std RMSE            |Mean NRMSE         |Std NRMSE           |
|-------------|-----------------------|------------------|--------------------|-------------------|--------------------|
|weight_decay |0                      |0.8301625034321937|0.008692520685285648|0.3848911755759455 |0.0123013310037532  |
|weight_decay |0.0001                 |0.8301704940067384|0.00880525048184499 |0.3848954650759864 |0.012323244664212696|
|weight_decay |0.001                  |0.8303791684257392|0.009538388056742102|0.38495198764751687|0.012452281723966188|
|weight_decay |0.01                   |0.832107907358337 |0.012199385666528548|0.3854089961460702 |0.012990782339559104|
|weight_decay |0.1                    |0.8800568182202984|0.02114737786213205 |0.4071090987351163 |0.013655672369881225|

Using a weight factor of 0 returned the lowest error across all evaluation metrics. The error is relatively consistent across all weights, again suggesting a minimal impact on the model's performance; however, error increases relatively significantly at a weight of 0.1. This indicates that when the model's weights are shrunk towards zero, the accuracy of the model is hindered, and the model has the potential to be overfit. 

### Theoretical Improvements 
Increasing the number of neurons beyond the optimal architecture did not improve model performance, suggesting that investigating different network depths and neuron distributions may be more beneficial. Further combinations of hyperparameters could also be investigated, particularly interactions between architecture, activation function, and learning rates near 0.001.

Since batch sizes between 16 and 256 produced comparable NRMSE values, more extreme batch sizes could be investigated to determine whether training time could be reduced without compromising predictive accuracy. Further investigation of weight decay would be a lower priority, as additional regularization did not improve model performance.

Increasing the number of epochs would only be beneficial if alternative architectures required longer training to converge. A larger dataset could also be investigated, if available, to determine whether the remaining prediction error could be reduced through additional training data.

### Comparable Model Performance
Comparing different machine learning models is important for determining whether increased model complexity provides meaningful improvements in predictive performance. Our optimized model can be compared to an optimized polynomial regression model to assess whether the increased complexity of the neural network provides sufficient improvements in predictive accuracy to justify the additional computational expense. Polynomial degrees of 1, 2, and 3 were evaluated using five-fold cross-validation, with the optimal degree, degree 3 being selected based on the lowest RMSE. Both optimized models were evaluated using the same independent testing dataset.

#### Table 7: Comparison of predictive performance between the optimized neural network and polynomial regression models.
|Target                                    |NN RMSE              |NN NRMSE          |Polynomial RMSE      |Polynomial NRMSE  |
|------------------------------------------|---------------------|------------------|---------------------|------------------|
|Specific Growth Rate [d^-1]               |0.026033289055517148 |0.3885565530674201|0.03137122232619284  |0.4682271988984006|
|Specific Death Rate [d^-1]                |0.0032592800047837886|0.2716066670653157|0.0033473732596200844|0.278947771635007 |
|Specific Production Rate [pg cell^-1 d^-1]|2.4703041485255826   |0.4626037731321316|2.888590733233155    |0.5409345942384185|

The neural network outperformed polynomial regression across all three target variables, achieving an overall reduction in mean NRMSE of 12.8%. The greatest improvements were observed for the specific growth and production rates, suggesting that the neural network was better able to capture their underlying nonlinear relationships with the input variables. However, the relatively small improvement of 2.6% for the specific death rate suggests that the additional model complexity may not be justified for this target alone.

In terms of computational expense, the optimized neural network required approximately 3 minutes to train, whereas polynomial regression required less than one minute, including polynomial degree optimization. Despite requiring longer times, the neural network achieved a 12.8% reduction in mean NRMSE. Therefore, the neural network would be preferable when predictive accuracy is prioritized, while polynomial regression may be more practical when computational resources are limited.
