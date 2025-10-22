setwd("C:/Users/ADMIN/Desktop/Pratibha Mid Income")

if (!require ("caret")) install.packages("caret", dependencies = TRUE)
if (!require ("randomForest")) install.packages("randomForest", dependencies = TRUE)
if (!require ("xlsx")) install.packages("xlsx", dependencies = TRUE)
if (!require ("Boruta")) install.packages("Boruta", dependencies = TRUE)

library(xlsx)
library(caret)
library(Boruta)
library(randomForest)

#########################################################################################
#   1.  Data import
#########################################################################################

df <- read.xlsx("data_march.xlsx", sheetName = "Sheet4")

colSums(is.na(df))
table(df$Value)

df1<- df[,-c(1,2)]
str(df1)

df1$Value <- as.factor(df1$Value)
str(df1)

###############################
# Data partition

preProcess_scale <- preProcess(df1[,1:28], method = 'pca')

summary(preProcess_scale)

pca_importance <- preProcess_scale$rotation  # Loadings for PC1

write.xlsx(pca_importance,"rotation.xlsx")

important_features <- names(sort(abs(pca_importance), decreasing = TRUE))[1:10]
data <- predict(preProcess_scale, newdata = df1)
data1<- as.data.frame(data)
str(data1)

# Decide if a variable is important or not using Boruta

boruta_output <- Boruta(Value~., data= data1, doTrace=3)  
boruta_signif <- names(boruta_output$finalDecision[boruta_output$finalDecision %in% c("Confirmed")])  # collect Confirmed and Tentative variables
print(boruta_signif)  # significant variables
plot(boruta_output, cex.axis=.7, las=2, xlab="", main="Variable Importance") 
str(boruta_signif)

############### Tentative Fixation #######################################

data2<- TentativeRoughFix(boruta_output,averageOver = Inf)
plot(data2, cex.axis=.7, las=2, xlab="", main="Variable Importance") 

print(data2)  # significant variables

data3<-getSelectedAttributes(data2, withTentative = F)

data4 <- data[,c(data3)]


data5 <- data.frame(Group=data1$Value,data4)

summary(data5)

str(data5)
###############################################################

set.seed(12345)
# prefer createDataPartition over sample as it preserve the proportion y (Group) category variales
id <- createDataPartition(data5$Group, p = 0.8, list = FALSE)
trainData <- data5[id,]
testData <- data5[-id,]

table(trainData$Group)
str(trainData)
str(testData)

str(trainData)
########################################################################################################
#   6. Visualization of importance of variables using featurePlot()
#######################################################################################################

featurePlot(x = trainData[,-1],
            y = trainData$Group,
            plot = "box",
            strip = strip.custom(par.strip.text = list(cex = 0.7)),
            scales = list (x = list(relation = "free"), 
                           y = list(relation = "free")))

featurePlot(x = trainData[,-1],
            y = trainData$Group,
            plot = "density",
            strip = strip.custom(par.strip.text = list(cex = 0.7)),
            scales = list (x = list(relation = "free"), 
                           y = list(relation = "free")))

#########################################################################

fitControl <- trainControl(method = 'repeatedcv', # k-fold cross validation
                           number = 10, # number of folds
                           repeats = 5,
                           savePredictions = 'final', # saves predictions for optimal tuning parameter 
                           classProbs = T, # should class probabilities be returned
                           summaryFunction = twoClassSummary # results summary function
)

get_best_result = function(caret_fit) {
  best = which(rownames(caret_fit$results) == rownames(caret_fit$bestTune))
  best_result = caret_fit$results[best, ]
  rownames(best_result) = NULL
  best_result}

###################################################################################
# random forest
###################################################################################

set.seed(123)

customRF <- list(type = "Classification", library = "randomForest", loop = NULL)
customRF$parameters <- data.frame(parameter = c("mtry", "ntree"), class = rep("numeric", 2), label = c("mtry", "ntree"))
customRF$grid <- function(x, y, len = NULL, search = "grid") {}
customRF$fit <- function(x, y, wts, param, lev, last, weights, classProbs, ...) {
  randomForest(x, y, mtry = param$mtry, ntree=param$ntree, ...)}
customRF$predict <- function(modelFit, newdata, preProc = NULL, submodels = NULL)
  predict(modelFit, newdata)
customRF$prob <- function(modelFit, newdata, preProc = NULL, submodels = NULL)
  predict(modelFit, newdata, type = "prob")
customRF$sort <- function(x) x[order(x[,1]),]
customRF$levels <- function(x) x$classes

# train model


tunegrid <- expand.grid(.mtry=c(1:6), .ntree= c(170,190,210,230,250,300))

metric <- 'ROC'

model_RF8 <- train(Group~., data= trainData, method=customRF, 
                   metric=metric,
                   tuneGrid=tunegrid, 
                   trControl= fitControl)

summary(model_RF8)

get_best_result(model_RF8)

model_RF8$bestTune

plot(model_RF8, main = " Random Forest ROC Plot")

VIP_RF <-varImp(model_RF8)

imp_RF<-VIP_RF$importance

plot(varImp(model_RF8),main = "Random Forest variable of importance")
model_RF8$results
pre_RF1<- predict(model_RF8, testData)

confusionMatrix(testData$Group, pre_RF1, mode = 'everything')

################### FEATURE EXTRACTION
##  FEATURE SELECTION


pc_importance_RF <- VIP_RF$importance[,1]

# Extract PCA rotation (loadings)
pca_loadings <- abs(preProcess_scale$rotation[, 1:17])  # Select only the 17 PCs used in ML  # Absolute values to avoid sign confusion

# Ensure the importance vector has exactly 17 values
#pc_importance_RF <- pc_importance[1:17]

original_feature_importance_RF <- rowSums(pca_loadings %*% pc_importance_RF)

# Rank features by importance
important_features_RF <- sort(original_feature_importance_RF, decreasing = TRUE)

# Print top 10 most important original features
RF<- important_features_RF[1:30]
RF
####################################################################################
################################      SVM        ####################
#   SVM Model

model_svm <- train(Group ~., data = trainData, 
                   method = "svmLinear",
                   trControl = fitControl, 
                   tuneGrid = expand.grid(C = seq(0, 5, length = 30)))

plot(model_svm, main = "SVM ROC Plot")


get_best_result(model_svm)
VIP_svm<-varImp(model_svm)

SVM_vip<- VIP_svm$importance

plot(varImp(model_svm), main = "SVM variable of importance")
model_svm99$results
pre_svm1 <- predict(model_svm, testData)

confusionMatrix(testData$Group, pre_svm1, mode = 'everything')

############## SVM FEATURE SELECTION

pc_importance_SVM <- VIP_svm$importance[,1]

# Extract PCA rotation (loadings)
pca_loadings <- abs(preProcess_scale$rotation[, 1:17])  # Select only the 17 PCs used in ML  # Absolute values to avoid sign confusion

# Ensure the importance vector has exactly 17 values
#pc_importance_RF <- pc_importance[1:17]

original_feature_importance_SVM <- rowSums(pca_loadings %*% pc_importance_SVM)

# Rank features by importance
important_features_SVM <- sort(original_feature_importance_SVM, decreasing = TRUE)

# Print top 10 most important original features
SVM<- important_features_SVM[1:30]

SVM

###################################################################################
# LOGISTIC REGRESSION MODEL TRAINING
###################################################################################

# Metric for evaluation
metric <- "ROC"

# Train logistic regression (glm with binomial family)
model_LOG <- train(Group ~ ., 
                   data = trainData,
                   method = "glm", 
                   family = "binomial",
                   metric = metric,
                   trControl = fitControl)

# Model summary
summary(model_LOG)

# Best result
get_best_result(model_LOG)

# Model coefficients
coef(model_LOG$finalModel)

###################################################################################
# VARIABLE IMPORTANCE
###################################################################################

VIP_LOG <- varImp(model_LOG, scale = TRUE)
imp_LOG <- VIP_LOG$importance

# Plot variable importance
plot(VIP_LOG, main = "Logistic Regression Variable Importance")

###################################################################################
# MODEL EVALUATION ON TEST DATA
###################################################################################

# Predict probabilities and classes
pre_LOG1 <- predict(model_LOG, testData)

# Confusion matrix
confusionMatrix(testData$Group, pre_LOG1, mode = "everything")

# ROC Curve
roc_obj <- roc(response = testData$Group, predictor = pre_LOG[,2])
plot(roc_obj, main = "ROC Curve - Logistic Regression")
auc(roc_obj)


pc_importance_Logit <- VIP_LOG$importance[,1]

# Extract PCA rotation (loadings)
pca_loadings <- abs(preProcess_scale$rotation[, 1:17])  # Select only the 17 PCs used in ML  # Absolute values to avoid sign confusion

# Ensure the importance vector has exactly 17 values
#pc_importance_RF <- pc_importance[1:17]

original_feature_importance_SVM <- rowSums(pca_loadings %*% 
                                             pc_importance_Logit)

# Rank features by importance
important_features_Logit <- sort(original_feature_importance_SVM, decreasing = TRUE)

# Print top 10 most important original features
Logit<- important_features_Logit[1:30]
