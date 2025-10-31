# Advanced Analytics Hands-on Practice Notebook (R Version)
# Exercises: Logistic Regression, Naive Bayes, Feature Scaling, A/B Testing

# 1. Libraries
library(dplyr)
library(ggplot2)
library(caret)
library(e1071) # Naive Bayes

# 2. Sample Dataset
df <- data.frame(
  Age = c(25,40,35,50,28,32,45,38,41,30),
  Income = c(50000,60000,58000,45000,52000,61000,55000,62000,59000,57000),
  Visits = c(3,2,4,1,5,3,2,4,3,3),
  Purchased = c(1,0,1,0,1,0,1,0,1,0)
)

# 3. Feature Scaling
X <- df[, c('Age','Income','Visits')]
X_scaled <- scale(X)
y <- df$Purchased

# 4. Train/Test Split
set.seed(42)
trainIndex <- createDataPartition(y, p = .7, list = FALSE)
X_train <- X_scaled[trainIndex, ]
y_train <- y[trainIndex]
X_test <- X_scaled[-trainIndex, ]
y_test <- y[-trainIndex]

# 5. Logistic Regression
log_model <- glm(y_train ~ X_train, family = binomial)
summary(log_model)
pred_log <- ifelse(predict(log_model, as.data.frame(X_test), type='response') > 0.5, 1, 0)
confusionMatrix(as.factor(pred_log), as.factor(y_test))

# 6. Naive Bayes
nb_model <- naiveBayes(as.factor(y_train) ~ ., data = as.data.frame(X_train))
pred_nb <- predict(nb_model, as.data.frame(X_test))
confusionMatrix(pred_nb, as.factor(y_test))

# 7. Visualizations
# Feature Coefficients
coeff <- coef(log_model)
barplot(coeff[-1], names.arg = c('Age','Income','Visits'), main='Logistic Regression Coefficients')

# Scatter plot Age vs Income by Purchased
ggplot(df, aes(x=Age, y=Income, color=factor(Purchased))) + geom_point(size=3) + labs(title='Age vs Income by Purchase')

# Histogram of Visits
ggplot(df, aes(x=Visits)) + geom_histogram(binwidth=1, fill='skyblue') + labs(title='Distribution of Visits')

# 8. Exercise 2: Adding Categorical Features
set.seed(42)
df$Gender <- sample(0:1, nrow(df), replace=TRUE)
df$Region <- sample(0:1, nrow(df), replace=TRUE)

X_new <- df[, c('Age','Income','Visits','Gender','Region')]
X_new_scaled <- scale(X_new)
log_model_new <- glm(Purchased ~ ., data=as.data.frame(cbind(Purchased=y, X_new_scaled)), family=binomial)
summary(log_model_new)

# 9. Exercise 3: Scaling vs No Scaling
# Without scaling
log_model_noscale <- glm(Purchased ~ Age + Income + Visits + Gender + Region, data=df, family=binomial)
summary(log_model_noscale)

# With scaling
log_model_scaled <- glm(Purchased ~ ., data=as.data.frame(cbind(Purchased=y, X_new_scaled)), family=binomial)
summary(log_model_scaled)

# 10. Exercise 4: Simulated A/B Data
set.seed(42)
df_ab <- data.frame(
  Variant = sample(0:1, 100, replace=TRUE),
  Purchased = rbinom(100,1,0.4)
)
logit_ab <- glm(Purchased ~ Variant, data=df_ab, family=binomial)
summary(logit_ab)

