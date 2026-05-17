library(lightgbm)
library(caret)
library(pROC)

x <- read.csv(file = "kaggle_data.csv", header = T)
x <- x[, c(15, 1:14)] # target 
names(x)[1] <- "y"

# Split features, labels, and misclassification costs
x1 <- x[, 1:11]
labels <- x1$y
features <- subset(x1, select = -y)

cost <- x[, 12:13]
names(cost) <- c("cfp", "cfn")

#################### Cost Sensitive LightGBM (IDCS-LightGBM 10x 5-Fold) ###################
# Extract feature matrix and label vector
labels <- x1$y
features <- subset(x1, select = -y)

# Define loss function
create_cost_sensitive_loss_lgb <- function(train_cost) {
  scale_factor <- mean(c(mean(train_cost$cfn), mean(train_cost$cfp))) 
  
  function(preds, dtrain) {
    labels <- dtrain$get_field("label") 
    preds <- 1 / (1 + exp(-preds))
    
    C_FN_i <- train_cost$cfn
    C_FP_i <- train_cost$cfp
    
    grad <- ((1 - labels) * C_FP_i * preds - labels * C_FN_i * (1 - preds)) / scale_factor
    hess <- ((1 - labels) * C_FP_i * preds * (1 - preds) + 
               labels * C_FN_i * preds * (1 - preds)) / scale_factor
    
    return(list(grad = grad, hess = hess))
  }
}

# Model parameters
params_cs <- list(
  metric = "binary_logloss",
  num_leaves = 31,
  learning_rate = 0.05,
  feature_fraction = 0.9
)

# Initialize storage lists
all_metrics_idcs_lgb <- list()
run_counter <- 1

# 10x 5-fold cross-validation
for (run in 1:10) {
  set.seed(42 * run) 
  folds <- createFolds(labels, k = 5, list = TRUE, returnTrain = FALSE)
  
  for (i in seq_along(folds)) {
    train_index <- unlist(folds[-i]); test_index <- folds[[i]]
    
    train_features <- features[train_index, ]; train_labels <- labels[train_index]
    test_features <- features[test_index, ]; test_labels <- labels[test_index]
    train_cost <- cost[train_index, ]; test_cost <- cost[test_index, ]
    
    current_loss <- create_cost_sensitive_loss_lgb(train_cost)
    dtrain <- lgb.Dataset(data = as.matrix(train_features), label = train_labels)
    
    model <- lgb.train(
      params = params_cs,
      data = dtrain,
      nrounds = 100,
      verbose = -1,
      obj = current_loss
    )
    
    # 2. Grid search on training set for optimal threshold (Objective: Maximize Savings)
    train_raw_preds <- predict(model, as.matrix(train_features), type = "raw")
    train_preds <- 1 / (1 + exp(-train_raw_preds))
    
    candidate_thresholds <- seq(0.01, 0.99, by = 0.01)
    best_threshold <- 0.5
    best_train_savings <- -Inf
    
    for (th in candidate_thresholds) {
      train_pred_labels <- ifelse(train_preds > th, 1, 0)
      train_cost_fS <- sum((train_labels == 1 & train_pred_labels == 0) * train_cost$cfn +
                             (train_labels == 0 & train_pred_labels == 1) * train_cost$cfp)
      train_cost_lS <- min(sum(train_cost$cfn[train_labels == 1]), sum(train_cost$cfp[train_labels == 0]))
      train_savings <- ifelse(train_cost_lS != 0, (train_cost_lS - train_cost_fS) / train_cost_lS, 0)
      
      if (train_savings > best_train_savings) {
        best_train_savings <- train_savings
        best_threshold <- th
      }
    }
    
    # 3. Apply optimal threshold to test set predictions
    raw_preds <- predict(model, as.matrix(test_features), type = "raw")
    predictions <- 1 / (1 + exp(-raw_preds))
    predicted_labels <- ifelse(predictions > best_threshold, 1, 0)
    
    # Calculate evaluation metrics
    conf_matrix <- confusionMatrix(factor(predicted_labels, levels = c(0, 1)), 
                                   factor(test_labels, levels = c(0, 1)), positive = "1")
    
    TP <- conf_matrix$table[2, 2]; TN <- conf_matrix$table[1, 1] 
    FP <- conf_matrix$table[2, 1]; FN <- conf_matrix$table[1, 2] 
    
    cost_fS <- sum((test_labels == 1 & predicted_labels == 0) * test_cost$cfn + 
                     (test_labels == 0 & predicted_labels == 1) * test_cost$cfp)
    cost_lS <- min(sum(test_cost$cfn[test_labels == 1]), sum(test_cost$cfp[test_labels == 0]))
    savings_fS <- ifelse(cost_lS != 0, (cost_lS - cost_fS) / cost_lS, 0)
    
    roc_obj <- roc(test_labels, predictions, quiet = TRUE)
    precision_val <- ifelse((TP + FP) == 0, 0, TP / (TP + FP))
    
    all_metrics_idcs_lgb[[run_counter]] <- c(
      Accuracy = conf_matrix$overall["Accuracy"], AUC = auc(roc_obj),
      Sensitivity = conf_matrix$byClass["Sensitivity"], Specificity = conf_matrix$byClass["Specificity"],
      F1 = conf_matrix$byClass["F1"], Precision = precision_val, 
      TypeIError = FP / (TN + FP), TypeIIError = FN / (TP + FN), 
      Gmean = sqrt((TN/(FP+TN)) * (TP/(TP+FN))), 
      KS = max(roc_obj$sensitivities - (1 - roc_obj$specificities)), 
      Cost = cost_fS, Savings = savings_fS, Opt_Threshold = best_threshold
    )
    run_counter <- run_counter + 1
  }
}

metrics_matrix_idcs_lgb <- do.call(rbind, all_metrics_idcs_lgb)
metrics_matrix_idcs_lgb[is.na(metrics_matrix_idcs_lgb)] <- 0 

average_metrics_idcs_lgb <- colMeans(metrics_matrix_idcs_lgb)
std_metrics_idcs_lgb <- apply(metrics_matrix_idcs_lgb, 2, sd)

options(scipen = 999)
result_df_idcs_lgb <- data.frame(
  Metric = names(average_metrics_idcs_lgb),
  Mean = round(average_metrics_idcs_lgb, 4),
  SD = round(std_metrics_idcs_lgb, 4)
)
print(result_df_idcs_lgb)
######################################### Cost Sensitive XGBoost (IDCS-XGBoost 10x 5-Fold) ################################
library(xgboost)
library(pROC)
library(caret)

create_cost_sensitive_loss_xgb <- function(train_cost) {
  scale_factor <- mean(c(mean(train_cost$cfn), mean(train_cost$cfp))) 
  
  function(preds, dtrain) {
    labels <- getinfo(dtrain, "label")
    preds <- 1 / (1 + exp(-preds))
    C_FN_i <- train_cost$cfn
    C_FP_i <- train_cost$cfp
    
    grad <- ((1 - labels) * C_FP_i * preds - labels * C_FN_i * (1 - preds)) / scale_factor
    hess <- ((1 - labels) * C_FP_i * preds * (1 - preds) + 
               labels * C_FN_i * preds * (1 - preds)) / scale_factor
    
    return(list(grad = grad, hess = hess))
  }
}

xgb_params <- list(
  eval_metric = "logloss", eta = 0.05, max_depth = 6, subsample = 0.8, colsample_bytree = 0.8
)

all_metrics_idcs_xgb <- list()
run_counter <- 1

for (run in 1:10) {
  set.seed(42 * run) 
  folds <- createFolds(labels, k = 5, list = TRUE, returnTrain = FALSE)
  
  for (i in seq_along(folds)) {
    train_index <- unlist(folds[-i]); test_index <- folds[[i]]
    
    train_features <- features[train_index, ]; train_labels <- labels[train_index]
    test_features <- features[test_index, ]; test_labels <- labels[test_index]
    train_cost <- cost[train_index, ]; test_cost <- cost[test_index, ]
    
    dtrain_xgb <- xgb.DMatrix(data = as.matrix(train_features), label = train_labels)
    dtest_xgb <- xgb.DMatrix(data = as.matrix(test_features))
    
    current_obj <- create_cost_sensitive_loss_xgb(train_cost) 
    
    model <- xgb.train(
      params = xgb_params, data = dtrain_xgb, nrounds = 100, verbose = 0, obj = current_obj
    )
    
    # 2. Grid search on training set for optimal threshold (Objective: Maximize Savings)
    train_raw_preds <- predict(model, dtrain_xgb)
    train_preds <- 1 / (1 + exp(-train_raw_preds))
    
    candidate_thresholds <- seq(0.01, 0.99, by = 0.01)
    best_threshold <- 0.5
    best_train_savings <- -Inf
    
    for (th in candidate_thresholds) {
      train_pred_labels <- ifelse(train_preds > th, 1, 0)
      train_cost_fS <- sum((train_labels == 1 & train_pred_labels == 0) * train_cost$cfn +
                             (train_labels == 0 & train_pred_labels == 1) * train_cost$cfp)
      train_cost_lS <- min(sum(train_cost$cfn[train_labels == 1]), sum(train_cost$cfp[train_labels == 0]))
      train_savings <- ifelse(train_cost_lS != 0, (train_cost_lS - train_cost_fS) / train_cost_lS, 0)
      
      if (train_savings > best_train_savings) {
        best_train_savings <- train_savings
        best_threshold <- th
      }
    }

    # 3. Apply threshold to test set
    raw_preds <- predict(model, dtest_xgb)
    predictions <- 1 / (1 + exp(-raw_preds))
    predicted_labels <- ifelse(predictions > best_threshold, 1, 0)
    
    conf_matrix <- confusionMatrix(factor(predicted_labels, levels = c(0, 1)), 
                                   factor(test_labels, levels = c(0, 1)), positive = "1")
    
    TP <- conf_matrix$table[2, 2]; TN <- conf_matrix$table[1, 1] 
    FP <- conf_matrix$table[2, 1]; FN <- conf_matrix$table[1, 2] 
    
    cost_fS <- sum((test_labels == 1 & predicted_labels == 0) * test_cost$cfn + 
                     (test_labels == 0 & predicted_labels == 1) * test_cost$cfp)
    cost_lS <- min(sum(test_cost$cfn[test_labels == 1]), sum(test_cost$cfp[test_labels == 0]))
    savings_fS <- ifelse(cost_lS != 0, (cost_lS - cost_fS) / cost_lS, 0)
    
    roc_obj <- roc(test_labels, predictions, quiet = TRUE)
    precision_val <- ifelse((TP + FP) == 0, 0, TP / (TP + FP))
    
    all_metrics_idcs_xgb[[run_counter]] <- c(
      Accuracy = conf_matrix$overall["Accuracy"], AUC = auc(roc_obj),
      Sensitivity = conf_matrix$byClass["Sensitivity"], Specificity = conf_matrix$byClass["Specificity"],
      F1 = conf_matrix$byClass["F1"], Precision = precision_val, 
      TypeIError = FP / (TN + FP), TypeIIError = FN / (TP + FN), 
      Gmean = sqrt((TN/(FP+TN)) * (TP/(TP+FN))), 
      KS = max(roc_obj$sensitivities - (1 - roc_obj$specificities)), 
      Cost = cost_fS, Savings = savings_fS, Opt_Threshold = best_threshold
    )
    run_counter <- run_counter + 1
  }
}

metrics_matrix_idcs_xgb <- do.call(rbind, all_metrics_idcs_xgb)
metrics_matrix_idcs_xgb[is.na(metrics_matrix_idcs_xgb)] <- 0

average_metrics_idcs_xgb <- colMeans(metrics_matrix_idcs_xgb)
std_metrics_idcs_xgb <- apply(metrics_matrix_idcs_xgb, 2, sd)

result_df_idcs_xgb <- data.frame(
  Metric = names(average_metrics_idcs_xgb),
  Mean = round(average_metrics_idcs_xgb, 4),
  SD = round(std_metrics_idcs_xgb, 4)
)
print(result_df_idcs_xgb)

################# CCS-LightGBM #################
params_ccs_lgb <- list(
  objective = "binary",        
  metric = "binary_logloss",
  num_leaves = 31,
  learning_rate = 0.05,
  feature_fraction = 0.9
)

all_metrics_ccs_lgb <- list()
run_counter <- 1

for (run in 1:10) {
  set.seed(42 * run) 
  folds <- createFolds(labels, k = 5, list = TRUE, returnTrain = FALSE)
  
  for (i in seq_along(folds)) {
    train_index <- unlist(folds[-i]); test_index <- folds[[i]]
    
    train_features <- features[train_index, ]; train_labels <- labels[train_index]
    test_features <- features[test_index, ]; test_labels <- labels[test_index]
    train_cost <- cost[train_index, ]; test_cost <- cost[test_index, ]
    
    # Class-level weighting
    scale_weight <- sum(train_labels == 0) / sum(train_labels == 1)
    current_params <- params_ccs_lgb
    current_params$scale_pos_weight <- scale_weight
    
    dtrain <- lgb.Dataset(data = as.matrix(train_features), label = train_labels)
    
    model <- lgb.train(
      params = current_params,
      data = dtrain,
      nrounds = 100,
      verbose = -1
    )

    # 2. Grid search on training set for optimal threshold (Objective: Maximize Savings)
    train_preds <- predict(model, as.matrix(train_features))
    
    candidate_thresholds <- seq(0.01, 0.99, by = 0.01)
    best_threshold <- 0.5
    best_train_savings <- -Inf
    
    for (th in candidate_thresholds) {
      train_pred_labels <- ifelse(train_preds > th, 1, 0)
      train_cost_fS <- sum((train_labels == 1 & train_pred_labels == 0) * train_cost$cfn +
                             (train_labels == 0 & train_pred_labels == 1) * train_cost$cfp)
      train_cost_lS <- min(sum(train_cost$cfn[train_labels == 1]), sum(train_cost$cfp[train_labels == 0]))
      train_savings <- ifelse(train_cost_lS != 0, (train_cost_lS - train_cost_fS) / train_cost_lS, 0)
      
      if (train_savings > best_train_savings) {
        best_train_savings <- train_savings
        best_threshold <- th
      }
    }
    
    # 3. Apply threshold to test set
    predictions <- predict(model, as.matrix(test_features))
    predicted_labels <- ifelse(predictions > best_threshold, 1, 0)
    
    conf_matrix <- confusionMatrix(factor(predicted_labels, levels = c(0, 1)), 
                                   factor(test_labels, levels = c(0, 1)), positive = "1")
    
    TP <- conf_matrix$table[2, 2]; TN <- conf_matrix$table[1, 1] 
    FP <- conf_matrix$table[2, 1]; FN <- conf_matrix$table[1, 2] 
    
    cost_fS <- sum((test_labels == 1 & predicted_labels == 0) * test_cost$cfn + 
                     (test_labels == 0 & predicted_labels == 1) * test_cost$cfp)
    cost_lS <- min(sum(test_cost$cfn[test_labels == 1]), sum(test_cost$cfp[test_labels == 0]))
    savings_fS <- ifelse(cost_lS != 0, (cost_lS - cost_fS) / cost_lS, 0)
    
    roc_obj <- roc(test_labels, predictions, quiet = TRUE)
    precision_val <- ifelse((TP + FP) == 0, 0, TP / (TP + FP))
    
    all_metrics_ccs_lgb[[run_counter]] <- c(
      Accuracy = conf_matrix$overall["Accuracy"], AUC = auc(roc_obj),
      Sensitivity = conf_matrix$byClass["Sensitivity"], Specificity = conf_matrix$byClass["Specificity"],
      F1 = conf_matrix$byClass["F1"], Precision = precision_val, 
      TypeIError = FP / (TN + FP), TypeIIError = FN / (TP + FN), 
      Gmean = sqrt((TN/(FP+TN)) * (TP/(TP+FN))), 
      KS = max(roc_obj$sensitivities - (1 - roc_obj$specificities)), 
      Cost = cost_fS, Savings = savings_fS, Opt_Threshold = best_threshold
    )
    run_counter <- run_counter + 1
  }
}

metrics_matrix_ccs_lgb <- do.call(rbind, all_metrics_ccs_lgb)
metrics_matrix_ccs_lgb[is.na(metrics_matrix_ccs_lgb)] <- 0 

average_metrics_ccs_lgb <- colMeans(metrics_matrix_ccs_lgb)
std_metrics_ccs_lgb <- apply(metrics_matrix_ccs_lgb, 2, sd)

result_df_ccs_lgb <- data.frame(
  Metric = names(average_metrics_ccs_lgb),
  Mean = round(average_metrics_ccs_lgb, 4),
  SD = round(std_metrics_ccs_lgb, 4)
)

print(result_df_ccs_lgb)

################# CCS-XGBoost #################
xgb_params_ccs <- list(
  eval_metric = "logloss", 
  eta = 0.05, 
  max_depth = 6, 
  subsample = 0.8, 
  colsample_bytree = 0.8
)

all_metrics_ccs_xgb <- list()
run_counter <- 1

for (run in 1:10) {
  set.seed(42 * run) 
  folds <- createFolds(labels, k = 5, list = TRUE, returnTrain = FALSE)
  
  for (i in seq_along(folds)) {
    train_index <- unlist(folds[-i]); test_index <- folds[[i]]
    
    train_features <- features[train_index, ]; train_labels <- labels[train_index]
    test_features <- features[test_index, ]; test_labels <- labels[test_index]
    train_cost <- cost[train_index, ]; test_cost <- cost[test_index, ]
    
    # Class-level weighting
    scale_weight <- sum(train_labels == 0) / sum(train_labels == 1)
    current_params <- xgb_params_ccs
    current_params$scale_pos_weight <- scale_weight
    
    dtrain_xgb <- xgb.DMatrix(data = as.matrix(train_features), label = train_labels)
    dtest_xgb <- xgb.DMatrix(data = as.matrix(test_features))
    
    model <- xgb.train(
      params = current_params, 
      data = dtrain_xgb, 
      nrounds = 100, 
      verbose = 0, 
      objective = "binary:logistic"
    )

    # 2. Grid search on training set for optimal threshold (Objective: Maximize Savings)

    train_preds <- predict(model, dtrain_xgb)
    candidate_thresholds <- seq(0.01, 0.99, by = 0.01)
    best_threshold <- 0.5
    best_train_savings <- -Inf
    
    for (th in candidate_thresholds) {
      train_pred_labels <- ifelse(train_preds > th, 1, 0)
      train_cost_fS <- sum((train_labels == 1 & train_pred_labels == 0) * train_cost$cfn +
                             (train_labels == 0 & train_pred_labels == 1) * train_cost$cfp)
      train_cost_lS <- min(sum(train_cost$cfn[train_labels == 1]), sum(train_cost$cfp[train_labels == 0]))
      train_savings <- ifelse(train_cost_lS != 0, (train_cost_lS - train_cost_fS) / train_cost_lS, 0)
      
      if (train_savings > best_train_savings) {
        best_train_savings <- train_savings
        best_threshold <- th
      }
    }
    
    # 3. Apply threshold to test set
    predictions <- predict(model, dtest_xgb)
    predicted_labels <- ifelse(predictions > best_threshold, 1, 0)
    
    conf_matrix <- confusionMatrix(factor(predicted_labels, levels = c(0, 1)), 
                                   factor(test_labels, levels = c(0, 1)), positive = "1")
    
    TP <- conf_matrix$table[2, 2]; TN <- conf_matrix$table[1, 1] 
    FP <- conf_matrix$table[2, 1]; FN <- conf_matrix$table[1, 2] 
    
    cost_fS <- sum((test_labels == 1 & predicted_labels == 0) * test_cost$cfn + 
                     (test_labels == 0 & predicted_labels == 1) * test_cost$cfp)
    cost_lS <- min(sum(test_cost$cfn[test_labels == 1]), sum(test_cost$cfp[test_labels == 0]))
    savings_fS <- ifelse(cost_lS != 0, (cost_lS - cost_fS) / cost_lS, 0)
    
    roc_obj <- roc(test_labels, predictions, quiet = TRUE)
    precision_val <- ifelse((TP + FP) == 0, 0, TP / (TP + FP))
    
    all_metrics_ccs_xgb[[run_counter]] <- c(
      Accuracy = conf_matrix$overall["Accuracy"], AUC = auc(roc_obj),
      Sensitivity = conf_matrix$byClass["Sensitivity"], Specificity = conf_matrix$byClass["Specificity"],
      F1 = conf_matrix$byClass["F1"], Precision = precision_val, 
      TypeIError = FP / (TN + FP), TypeIIError = FN / (TP + FN), 
      Gmean = sqrt((TN/(FP+TN)) * (TP/(TP+FN))), 
      KS = max(roc_obj$sensitivities - (1 - roc_obj$specificities)), 
      Cost = cost_fS, Savings = savings_fS, Opt_Threshold = best_threshold
    )
    run_counter <- run_counter + 1
  }
}

metrics_matrix_ccs_xgb <- do.call(rbind, all_metrics_ccs_xgb)
metrics_matrix_ccs_xgb[is.na(metrics_matrix_ccs_xgb)] <- 0

average_metrics_ccs_xgb <- colMeans(metrics_matrix_ccs_xgb)
std_metrics_ccs_xgb <- apply(metrics_matrix_ccs_xgb, 2, sd)

result_df_ccs_xgb <- data.frame(
  Metric = names(average_metrics_ccs_xgb),
  Mean = round(average_metrics_ccs_xgb, 4),
  SD = round(std_metrics_ccs_xgb, 4)
)
print(result_df_ccs_xgb)

#########################  Logistic Regression (LR) #################################### 
library(pROC)
library(caret)

all_metrics_lr <- list()
run_counter <- 1

for (run in 1:10) {
  set.seed(42 * run) 
  folds <- createFolds(labels, k = 5, list = TRUE, returnTrain = FALSE)
  
  for (i in seq_along(folds)) {
    train_index <- unlist(folds[-i]); test_index <- folds[[i]]
    
    train_features <- features[train_index, ]; train_labels <- labels[train_index]
    test_features <- features[test_index, ]; test_labels <- labels[test_index]
    train_cost <- cost[train_index, ]; test_cost <- cost[test_index, ]

    lr_model <- glm(train_labels ~., data = as.data.frame(train_features), family = binomial())
    
    # Grid search on training set for optimal threshold (Objective: Maximize Savings)
    train_preds <- predict(lr_model, newdata = as.data.frame(train_features), type = "response")
    
    candidate_thresholds <- seq(0.01, 0.99, by = 0.01)
    best_threshold <- 0.5
    best_train_savings <- -Inf
    
    for (th in candidate_thresholds) {
      train_pred_labels <- ifelse(train_preds > th, 1, 0)
      train_cost_fS <- sum((train_labels == 1 & train_pred_labels == 0) * train_cost$cfn +
                             (train_labels == 0 & train_pred_labels == 1) * train_cost$cfp)
      train_cost_lS <- min(sum(train_cost$cfn[train_labels == 1]), sum(train_cost$cfp[train_labels == 0]))
      train_savings <- ifelse(train_cost_lS != 0, (train_cost_lS - train_cost_fS) / train_cost_lS, 0)
      
      if (train_savings > best_train_savings) {
        best_train_savings <- train_savings
        best_threshold <- th
      }
    }
    
    # Apply threshold to test set

    predictions <- predict(lr_model, newdata = as.data.frame(test_features), type = "response")
    predicted_labels <- ifelse(predictions > best_threshold, 1, 0)
    
    # Calculate evaluation metrics
    conf_matrix <- confusionMatrix(factor(predicted_labels, levels = c(0, 1)), 
                                   factor(test_labels, levels = c(0, 1)), positive = "1")
    TP <- conf_matrix$table[2, 2]; TN <- conf_matrix$table[1, 1] 
    FP <- conf_matrix$table[2, 1]; FN <- conf_matrix$table[1, 2] 
    
    cost_fS <- sum((test_labels == 1 & predicted_labels == 0) * test_cost$cfn + 
                     (test_labels == 0 & predicted_labels == 1) * test_cost$cfp)
    cost_lS <- min(sum(test_cost$cfn[test_labels == 1]), sum(test_cost$cfp[test_labels == 0]))
    savings_fS <- ifelse(cost_lS != 0, (cost_lS - cost_fS) / cost_lS, 0)
    
    roc_obj <- roc(test_labels, predictions, quiet = TRUE)
    precision_val <- ifelse((TP + FP) == 0, 0, TP / (TP + FP))
    
    all_metrics_lr[[run_counter]] <- c(
      Accuracy = conf_matrix$overall["Accuracy"], AUC = auc(roc_obj),
      Sensitivity = conf_matrix$byClass["Sensitivity"], Specificity = conf_matrix$byClass["Specificity"],
      F1 = conf_matrix$byClass["F1"], Precision = precision_val, 
      TypeIError = FP / (TN + FP), TypeIIError = FN / (TP + FN), 
      Gmean = sqrt((TN/(FP+TN)) * (TP/(TP+FN))), 
      KS = max(roc_obj$sensitivities - (1 - roc_obj$specificities)), 
      Cost = cost_fS, Savings = savings_fS, Opt_Threshold = best_threshold
    )
    run_counter <- run_counter + 1
  }
}

metrics_matrix_lr <- do.call(rbind, all_metrics_lr)
metrics_matrix_lr[is.na(metrics_matrix_lr)] <- 0 

average_metrics_lr <- colMeans(metrics_matrix_lr)
std_metrics_lr <- apply(metrics_matrix_lr, 2, sd)

result_df_lr <- data.frame(
  Metric = names(average_metrics_lr),
  Mean = round(average_metrics_lr, 4),
  SD = round(std_metrics_lr, 4)
)
print(result_df_lr)

###########################  Random Forest (RF) #############################
library(randomForest)

all_metrics_rf <- list()
run_counter <- 1

for (run in 1:10) {
  print(run)
  set.seed(42 * run) 
  folds <- createFolds(labels, k = 5, list = TRUE, returnTrain = FALSE)
  
  for (i in seq_along(folds)) {
    train_index <- unlist(folds[-i]); test_index <- folds[[i]]
    
    train_features <- features[train_index, ]; train_labels <- labels[train_index]
    test_features <- features[test_index, ]; test_labels <- labels[test_index]
    train_cost <- cost[train_index, ]; test_cost <- cost[test_index, ]
    
    model <- randomForest(x = as.data.frame(train_features), 
                          y = as.factor(train_labels), 
                          ntree = 500, 
                          importance = FALSE) 

    # Grid search on training set for optimal threshold (Objective: Maximize Savings)

    train_preds <- predict(model, newdata = as.data.frame(train_features), type = "prob")[, 2]
    
    candidate_thresholds <- seq(0.01, 0.99, by = 0.01)
    best_threshold <- 0.5
    best_train_savings <- -Inf
    
    for (th in candidate_thresholds) {
      train_pred_labels <- ifelse(train_preds > th, 1, 0)
      train_cost_fS <- sum((train_labels == 1 & train_pred_labels == 0) * train_cost$cfn +
                             (train_labels == 0 & train_pred_labels == 1) * train_cost$cfp)
      train_cost_lS <- min(sum(train_cost$cfn[train_labels == 1]), sum(train_cost$cfp[train_labels == 0]))
      train_savings <- ifelse(train_cost_lS != 0, (train_cost_lS - train_cost_fS) / train_cost_lS, 0)
      
      if (train_savings > best_train_savings) {
        best_train_savings <- train_savings
        best_threshold <- th
      }
    }
    
    # Apply threshold to test set
    predictions <- predict(model, newdata = as.data.frame(test_features), type = "prob")[, 2]
    predicted_labels <- ifelse(predictions > best_threshold, 1, 0)
    
    conf_matrix <- confusionMatrix(factor(predicted_labels, levels = c(0, 1)), 
                                   factor(test_labels, levels = c(0, 1)), positive = "1")
    TP <- conf_matrix$table[2, 2]; TN <- conf_matrix$table[1, 1] 
    FP <- conf_matrix$table[2, 1]; FN <- conf_matrix$table[1, 2] 
    
    cost_fS <- sum((test_labels == 1 & predicted_labels == 0) * test_cost$cfn + 
                     (test_labels == 0 & predicted_labels == 1) * test_cost$cfp)
    cost_lS <- min(sum(test_cost$cfn[test_labels == 1]), sum(test_cost$cfp[test_labels == 0]))
    savings_fS <- ifelse(cost_lS != 0, (cost_lS - cost_fS) / cost_lS, 0)
    
    roc_obj <- roc(test_labels, predictions, quiet = TRUE)
    precision_val <- ifelse((TP + FP) == 0, 0, TP / (TP + FP))
    
    all_metrics_rf[[run_counter]] <- c(
      Accuracy = conf_matrix$overall["Accuracy"], AUC = auc(roc_obj),
      Sensitivity = conf_matrix$byClass["Sensitivity"], Specificity = conf_matrix$byClass["Specificity"],
      F1 = conf_matrix$byClass["F1"], Precision = precision_val, 
      TypeIError = FP / (TN + FP), TypeIIError = FN / (TP + FN), 
      Gmean = sqrt((TN/(FP+TN)) * (TP/(TP+FN))), 
      KS = max(roc_obj$sensitivities - (1 - roc_obj$specificities)), 
      Cost = cost_fS, Savings = savings_fS, Opt_Threshold = best_threshold
    )
    run_counter <- run_counter + 1
  }
}

metrics_matrix_rf <- do.call(rbind, all_metrics_rf)
metrics_matrix_rf[is.na(metrics_matrix_rf)] <- 0 
average_metrics_rf <- colMeans(metrics_matrix_rf)
std_metrics_rf <- apply(metrics_matrix_rf, 2, sd)

result_df_rf <- data.frame(
  Metric = names(average_metrics_rf),
  Mean = round(average_metrics_rf, 4),
  SD = round(std_metrics_rf, 4)
)

print(result_df_rf)

#############################  Standard XGBoost ################################
xgb_params <- list(
  objective = "binary:logistic",
  eval_metric = "logloss",
  eta = 0.05,  
  max_depth = 6,  
  subsample = 0.8,
  colsample_bytree = 0.8
)

all_metrics_xgb <- list()
run_counter <- 1

for (run in 1:10) {
  set.seed(42 * run) 
  folds <- createFolds(labels, k = 5, list = TRUE, returnTrain = FALSE)
  
  for (i in seq_along(folds)) {
    train_index <- unlist(folds[-i]); test_index <- folds[[i]]
    
    train_features <- features[train_index, ]; train_labels <- labels[train_index]
    test_features <- features[test_index, ]; test_labels <- labels[test_index]
    train_cost <- cost[train_index, ]; test_cost <- cost[test_index, ]
    
    dtrain_xgb <- xgb.DMatrix(data = as.matrix(train_features), label = train_labels)
    dtest_xgb <- xgb.DMatrix(data = as.matrix(test_features))
    
    #  XGBoost
    model <- xgb.train(
      params = xgb_params,
      data = dtrain_xgb,
      nrounds = 100,
      verbose = 0
    )
    
    # Grid search on training set for optimal threshold (Objective: Maximize Savings)
    train_preds <- predict(model, dtrain_xgb)
    
    candidate_thresholds <- seq(0.01, 0.99, by = 0.01)
    best_threshold <- 0.5
    best_train_savings <- -Inf
    
    for (th in candidate_thresholds) {
      train_pred_labels <- ifelse(train_preds > th, 1, 0)
      train_cost_fS <- sum((train_labels == 1 & train_pred_labels == 0) * train_cost$cfn +
                             (train_labels == 0 & train_pred_labels == 1) * train_cost$cfp)
      train_cost_lS <- min(sum(train_cost$cfn[train_labels == 1]), sum(train_cost$cfp[train_labels == 0]))
      train_savings <- ifelse(train_cost_lS != 0, (train_cost_lS - train_cost_fS) / train_cost_lS, 0)
      
      if (train_savings > best_train_savings) {
        best_train_savings <- train_savings
        best_threshold <- th
      }
    }
    
    # Apply threshold to test set
    predictions <- predict(model, dtest_xgb)
    predicted_labels <- ifelse(predictions > best_threshold, 1, 0)
    
    conf_matrix <- confusionMatrix(factor(predicted_labels, levels = c(0, 1)), 
                                   factor(test_labels, levels = c(0, 1)), positive = "1")
    TP <- conf_matrix$table[2, 2]; TN <- conf_matrix$table[1, 1] 
    FP <- conf_matrix$table[2, 1]; FN <- conf_matrix$table[1, 2] 
    
    cost_fS <- sum((test_labels == 1 & predicted_labels == 0) * test_cost$cfn + 
                     (test_labels == 0 & predicted_labels == 1) * test_cost$cfp)
    cost_lS <- min(sum(test_cost$cfn[test_labels == 1]), sum(test_cost$cfp[test_labels == 0]))
    savings_fS <- ifelse(cost_lS != 0, (cost_lS - cost_fS) / cost_lS, 0)
    
    roc_obj <- roc(test_labels, predictions, quiet = TRUE)
    precision_val <- ifelse((TP + FP) == 0, 0, TP / (TP + FP))
    
    all_metrics_xgb[[run_counter]] <- c(
      Accuracy = conf_matrix$overall["Accuracy"], AUC = auc(roc_obj),
      Sensitivity = conf_matrix$byClass["Sensitivity"], Specificity = conf_matrix$byClass["Specificity"],
      F1 = conf_matrix$byClass["F1"], Precision = precision_val, 
      TypeIError = FP / (TN + FP), TypeIIError = FN / (TP + FN), 
      Gmean = sqrt((TN/(FP+TN)) * (TP/(TP+FN))), 
      KS = max(roc_obj$sensitivities - (1 - roc_obj$specificities)), 
      Cost = cost_fS, Savings = savings_fS, Opt_Threshold = best_threshold
    )
    run_counter <- run_counter + 1
  }
}

metrics_matrix_xgb <- do.call(rbind, all_metrics_xgb)
metrics_matrix_xgb[is.na(metrics_matrix_xgb)] <- 0 

average_metrics_xgb <- colMeans(metrics_matrix_xgb)
std_metrics_xgb <- apply(metrics_matrix_xgb, 2, sd)

result_df_xgb <- data.frame(
  Metric = names(average_metrics_xgb),
  Mean = round(average_metrics_xgb, 4),
  SD = round(std_metrics_xgb, 4)
)

print(result_df_xgb)

###################################### Standard LightGBM ###################################
all_metrics_lgb_std <- list()
run_counter <- 1

params_std <- list(
  objective = "binary",
  metric = "binary_logloss",
  num_leaves = 31,
  learning_rate = 0.05,
  feature_fraction = 0.9
)

for (run in 1:10) {
  set.seed(42 * run) 
  folds <- createFolds(labels, k = 5, list = TRUE, returnTrain = FALSE)
  
  for (i in seq_along(folds)) {
    train_index <- unlist(folds[-i]); test_index <- folds[[i]]
    
    train_features <- features[train_index, ]; train_labels <- labels[train_index]
    test_features <- features[test_index, ]; test_labels <- labels[test_index]
    train_cost <- cost[train_index, ]; test_cost <- cost[test_index, ]
    
    dtrain <- lgb.Dataset(data = as.matrix(train_features), label = train_labels)
    
    model <- lgb.train(
      params = params_std,
      data = dtrain,
      nrounds = 100,
      verbose = -1
    )

    # Grid search on training set for optimal threshold (Objective: Maximize Savings)
    train_preds <- predict(model, as.matrix(train_features))
    
    candidate_thresholds <- seq(0.01, 0.99, by = 0.01)
    best_threshold <- 0.5
    best_train_savings <- -Inf
    
    for (th in candidate_thresholds) {
      train_pred_labels <- ifelse(train_preds > th, 1, 0)
      train_cost_fS <- sum((train_labels == 1 & train_pred_labels == 0) * train_cost$cfn +
                             (train_labels == 0 & train_pred_labels == 1) * train_cost$cfp)
      train_cost_lS <- min(sum(train_cost$cfn[train_labels == 1]), sum(train_cost$cfp[train_labels == 0]))
      train_savings <- ifelse(train_cost_lS != 0, (train_cost_lS - train_cost_fS) / train_cost_lS, 0)
      
      if (train_savings > best_train_savings) {
        best_train_savings <- train_savings
        best_threshold <- th
      }
    }

    # Apply threshold to test set
    predictions <- predict(model, as.matrix(test_features))
    predicted_labels <- ifelse(predictions > best_threshold, 1, 0)
    
    conf_matrix <- confusionMatrix(factor(predicted_labels, levels = c(0, 1)), 
                                   factor(test_labels, levels = c(0, 1)), positive = "1")
    TP <- conf_matrix$table[2, 2]; TN <- conf_matrix$table[1, 1] 
    FP <- conf_matrix$table[2, 1]; FN <- conf_matrix$table[1, 2] 
    
    cost_fS <- sum((test_labels == 1 & predicted_labels == 0) * test_cost$cfn + 
                     (test_labels == 0 & predicted_labels == 1) * test_cost$cfp)
    cost_lS <- min(sum(test_cost$cfn[test_labels == 1]), sum(test_cost$cfp[test_labels == 0]))
    savings_fS <- ifelse(cost_lS != 0, (cost_lS - cost_fS) / cost_lS, 0)
    
    roc_obj <- roc(test_labels, predictions, quiet = TRUE)
    precision_val <- ifelse((TP + FP) == 0, 0, TP / (TP + FP))
    
    all_metrics_lgb_std[[run_counter]] <- c(
      Accuracy = conf_matrix$overall["Accuracy"], AUC = auc(roc_obj),
      Sensitivity = conf_matrix$byClass["Sensitivity"], Specificity = conf_matrix$byClass["Specificity"],
      F1 = conf_matrix$byClass["F1"], Precision = precision_val, 
      TypeIError = FP / (TN + FP), TypeIIError = FN / (TP + FN), 
      Gmean = sqrt((TN/(FP+TN)) * (TP/(TP+FN))), 
      KS = max(roc_obj$sensitivities - (1 - roc_obj$specificities)), 
      Cost = cost_fS, Savings = savings_fS, Opt_Threshold = best_threshold
    )
    run_counter <- run_counter + 1
  }
}

metrics_matrix_lgb <- do.call(rbind, all_metrics_lgb_std)
metrics_matrix_lgb[is.na(metrics_matrix_lgb)] <- 0 

average_metrics_lgb <- colMeans(metrics_matrix_lgb)
std_metrics_lgb <- apply(metrics_matrix_lgb, 2, sd)

result_df_lgb <- data.frame(
  Metric = names(average_metrics_lgb),
  Mean = round(average_metrics_lgb, 4),
  SD = round(std_metrics_lgb, 4)
)

print(result_df_lgb)

######################################### SMOTE-LightGBM ###################################
params_smote_lgb <- list(
  objective = "binary",
  metric = "binary_logloss",
  num_leaves = 31,
  learning_rate = 0.05,
  feature_fraction = 0.9
)

all_metrics_smote_lgb <- list()
run_counter <- 1

for (run in 1:10) {
  print(run)
  set.seed(42 * run)
  folds <- createFolds(labels, k = 5, list = TRUE, returnTrain = FALSE)
  
  for (i in seq_along(folds)) {
    print(i)
    train_index <- unlist(folds[-i]); test_index <- folds[[i]]
    
    train_features <- features[train_index, ]; train_labels <- labels[train_index]
    test_features <- features[test_index, ]; test_labels <- labels[test_index]
    train_cost <- cost[train_index, ]; test_cost <- cost[test_index, ]
    
    # SMOTE
    train_data <- data.frame(train_features, Class = as.factor(train_labels))
    smote_data <- DMwR::SMOTE(Class ~ ., data = train_data, perc.over = 100, perc.under = 200)
    
    train_features_smote <- smote_data[, -ncol(smote_data)]
    train_labels_smote <- as.numeric(as.character(smote_data$Class))
    
    dtrain <- lgb.Dataset(data = as.matrix(train_features_smote), label = train_labels_smote)
    
    model <- lgb.train(
      params = params_smote_lgb,
      data = dtrain,
      nrounds = 100,
      verbose = -1
    )
    
    # Grid search on training set for optimal threshold (Objective: Maximize Savings)
    train_preds <- predict(model, as.matrix(train_features))
    
    candidate_thresholds <- seq(0.01, 0.99, by = 0.01)
    best_threshold <- 0.5
    best_train_savings <- -Inf
    
    for (th in candidate_thresholds) {
      train_pred_labels <- ifelse(train_preds > th, 1, 0)
      train_cost_fS <- sum((train_labels == 1 & train_pred_labels == 0) * train_cost$cfn +
                             (train_labels == 0 & train_pred_labels == 1) * train_cost$cfp)
      train_cost_lS <- min(sum(train_cost$cfn[train_labels == 1]), sum(train_cost$cfp[train_labels == 0]))
      train_savings <- ifelse(train_cost_lS != 0, (train_cost_lS - train_cost_fS) / train_cost_lS, 0)
      
      if (train_savings > best_train_savings) {
        best_train_savings <- train_savings
        best_threshold <- th
      }
    }
    
    # Apply threshold to test set
    predictions <- predict(model, as.matrix(test_features))
    predicted_labels <- ifelse(predictions > best_threshold, 1, 0)
    
    conf_matrix <- confusionMatrix(factor(predicted_labels, levels = c(0, 1)), 
                                   factor(test_labels, levels = c(0, 1)), positive = "1")
    TP <- conf_matrix$table[2, 2]; TN <- conf_matrix$table[1, 1] 
    FP <- conf_matrix$table[2, 1]; FN <- conf_matrix$table[1, 2] 
    
    cost_fS <- sum((test_labels == 1 & predicted_labels == 0) * test_cost$cfn + 
                     (test_labels == 0 & predicted_labels == 1) * test_cost$cfp)
    cost_lS <- min(sum(test_cost$cfn[test_labels == 1]), sum(test_cost$cfp[test_labels == 0]))
    savings_fS <- ifelse(cost_lS != 0, (cost_lS - cost_fS) / cost_lS, 0)
    
    roc_obj <- roc(test_labels, predictions, quiet = TRUE)
    precision_val <- ifelse((TP + FP) == 0, 0, TP / (TP + FP))
    
    all_metrics_smote_lgb[[run_counter]] <- c(
      Accuracy = conf_matrix$overall["Accuracy"], AUC = auc(roc_obj),
      Sensitivity = conf_matrix$byClass["Sensitivity"], Specificity = conf_matrix$byClass["Specificity"],
      F1 = conf_matrix$byClass["F1"], Precision = precision_val, 
      TypeIError = FP / (TN + FP), TypeIIError = FN / (TP + FN), 
      Gmean = sqrt((TN/(FP+TN)) * (TP/(TP+FN))), 
      KS = max(roc_obj$sensitivities - (1 - roc_obj$specificities)), 
      Cost = cost_fS, Savings = savings_fS, Opt_Threshold = best_threshold
    )
    run_counter <- run_counter + 1
  }
}

metrics_matrix_smote_lgb <- do.call(rbind, all_metrics_smote_lgb)
metrics_matrix_smote_lgb[is.na(metrics_matrix_smote_lgb)] <- 0 

average_metrics_smote_lgb <- colMeans(metrics_matrix_smote_lgb)
std_metrics_smote_lgb <- apply(metrics_matrix_smote_lgb, 2, sd)

result_df_smote_lgb <- data.frame(
  Metric = names(average_metrics_smote_lgb),
  Mean = round(average_metrics_smote_lgb, 4),
  SD = round(std_metrics_smote_lgb, 4)
)

print(result_df_smote_lgb)

############################  ROS-XGBoost  ##############################
xgb_params_ros <- list(
  objective = "binary:logistic",
  eval_metric = "logloss",
  eta = 0.05,
  max_depth = 6,
  subsample = 0.8,
  colsample_bytree = 0.8
)

all_metrics_ros_xgb <- list()
run_counter <- 1

for (run in 1:10) {
  print(run)
  set.seed(42 * run)
  folds <- createFolds(labels, k = 5, list = TRUE, returnTrain = FALSE)
  
  for (i in seq_along(folds)) {
    #print(i)
    train_index <- unlist(folds[-i]); test_index <- folds[[i]]
    
    train_features <- features[train_index, ]; train_labels <- labels[train_index]
    test_features <- features[test_index, ]; test_labels <- labels[test_index]
    train_cost <- cost[train_index, ]; test_cost <- cost[test_index, ]
    
    train_data <- data.frame(features = I(train_features), label = train_labels)
    minority_class_index <- which(train_data$label == 1)
    majority_class_index <- which(train_data$label == 0)
    n_minority <- length(minority_class_index)
    n_majority <- length(majority_class_index)
    n_to_sample <- n_majority - n_minority
    
    sampled_minority_index <- sample(minority_class_index, n_to_sample, replace = TRUE)
    oversampled_index <- c(majority_class_index, minority_class_index, sampled_minority_index)
    oversampled_train_data <- train_data[oversampled_index, ]
    
    dtrain_xgb <- xgb.DMatrix(data = as.matrix(oversampled_train_data$features), label = oversampled_train_data$label)
    dtest_xgb <- xgb.DMatrix(data = as.matrix(test_features))
    
    model <- xgb.train(
      params = xgb_params_ros,
      data = dtrain_xgb,
      nrounds = 100,
      verbose = 0
    )
    
    # Grid search on training set for optimal threshold (Objective: Maximize Savings)
    dtrain_original <- xgb.DMatrix(data = as.matrix(train_features))
    train_preds <- predict(model, dtrain_original)
    
    candidate_thresholds <- seq(0.01, 0.99, by = 0.01)
    best_threshold <- 0.5
    best_train_savings <- -Inf
    
    for (th in candidate_thresholds) {
      train_pred_labels <- ifelse(train_preds > th, 1, 0)
      train_cost_fS <- sum((train_labels == 1 & train_pred_labels == 0) * train_cost$cfn +
                             (train_labels == 0 & train_pred_labels == 1) * train_cost$cfp)
      train_cost_lS <- min(sum(train_cost$cfn[train_labels == 1]), sum(train_cost$cfp[train_labels == 0]))
      train_savings <- ifelse(train_cost_lS != 0, (train_cost_lS - train_cost_fS) / train_cost_lS, 0)
      
      if (train_savings > best_train_savings) {
        best_train_savings <- train_savings
        best_threshold <- th
      }
    }
    
    # Apply threshold to test set
    predictions <- predict(model, dtest_xgb)
    predicted_labels <- ifelse(predictions > best_threshold, 1, 0)
    
    conf_matrix <- confusionMatrix(factor(predicted_labels, levels = c(0, 1)), 
                                   factor(test_labels, levels = c(0, 1)), positive = "1")
    TP <- conf_matrix$table[2, 2]; TN <- conf_matrix$table[1, 1] 
    FP <- conf_matrix$table[2, 1]; FN <- conf_matrix$table[1, 2] 
    
    cost_fS <- sum((test_labels == 1 & predicted_labels == 0) * test_cost$cfn + 
                     (test_labels == 0 & predicted_labels == 1) * test_cost$cfp)
    cost_lS <- min(sum(test_cost$cfn[test_labels == 1]), sum(test_cost$cfp[test_labels == 0]))
    savings_fS <- ifelse(cost_lS != 0, (cost_lS - cost_fS) / cost_lS, 0)
    
    roc_obj <- roc(test_labels, predictions, quiet = TRUE)
    precision_val <- ifelse((TP + FP) == 0, 0, TP / (TP + FP))
    
    all_metrics_ros_xgb[[run_counter]] <- c(
      Accuracy = conf_matrix$overall["Accuracy"], AUC = auc(roc_obj),
      Sensitivity = conf_matrix$byClass["Sensitivity"], Specificity = conf_matrix$byClass["Specificity"],
      F1 = conf_matrix$byClass["F1"], Precision = precision_val, 
      TypeIError = FP / (TN + FP), TypeIIError = FN / (TP + FN), 
      Gmean = sqrt((TN/(FP+TN)) * (TP/(TP+FN))), 
      KS = max(roc_obj$sensitivities - (1 - roc_obj$specificities)), 
      Cost = cost_fS, Savings = savings_fS, Opt_Threshold = best_threshold
    )
    run_counter <- run_counter + 1
  }
}

metrics_matrix_ros_xgb <- do.call(rbind, all_metrics_ros_xgb)
metrics_matrix_ros_xgb[is.na(metrics_matrix_ros_xgb)] <- 0 

average_metrics_ros_xgb <- colMeans(metrics_matrix_ros_xgb)
std_metrics_ros_xgb <- apply(metrics_matrix_ros_xgb, 2, sd)

result_df_ros_xgb <- data.frame(
  Metric = names(average_metrics_ros_xgb),
  Mean = round(average_metrics_ros_xgb, 4),
  SD = round(std_metrics_ros_xgb, 4)
)

print(result_df_ros_xgb)

############################  RUS-XGBoost  ##############################
all_metrics_rus_xgb <- list() 
run_counter <- 1             
xgb_params_rus <- list(
  objective = "binary:logistic",
  eval_metric = "logloss",
  eta = 0.05,
  max_depth = 6,
  subsample = 0.8,
  colsample_bytree = 0.8
)

all_metrics_rus_xgb <- list()
run_counter <- 1

for (run in 1:10) {
  print(run)
  set.seed(42 * run)
  folds <- createFolds(labels, k = 5, list = TRUE, returnTrain = FALSE)
  
  for (i in seq_along(folds)) {
    #print(i)
    train_index <- unlist(folds[-i]); test_index <- folds[[i]]
    
    train_features <- features[train_index, ]; train_labels <- labels[train_index]
    test_features <- features[test_index, ]; test_labels <- labels[test_index]
    train_cost <- cost[train_index, ]; test_cost <- cost[test_index, ]
    
    # RUS
    train_data <- data.frame(features = I(train_features), label = train_labels)
    minority_class_index <- which(train_data$label == 1)
    majority_class_index <- which(train_data$label == 0)
    n_minority <- length(minority_class_index)
    
    # Randomly sample majority class to match minority class size
    set.seed(42 * run + i) 
    sampled_majority_index <- sample(majority_class_index, n_minority)
    undersampled_index <- c(minority_class_index, sampled_majority_index)
    undersampled_train_data <- train_data[undersampled_index, ]
    
    dtrain_xgb <- xgb.DMatrix(data = as.matrix(undersampled_train_data$features), label = undersampled_train_data$label)
    dtest_xgb <- xgb.DMatrix(data = as.matrix(test_features))
    
    model <- xgb.train(
      params = xgb_params_rus,
      data = dtrain_xgb,
      nrounds = 100,
      verbose = 0
    )
    
    # Grid search on training set for optimal threshold (Objective: Maximize Savings)
    dtrain_original <- xgb.DMatrix(data = as.matrix(train_features))
    train_preds <- predict(model, dtrain_original)
    
    candidate_thresholds <- seq(0.01, 0.99, by = 0.01)
    best_threshold <- 0.5
    best_train_savings <- -Inf
    
    for (th in candidate_thresholds) {
      train_pred_labels <- ifelse(train_preds > th, 1, 0)
      train_cost_fS <- sum((train_labels == 1 & train_pred_labels == 0) * train_cost$cfn +
                             (train_labels == 0 & train_pred_labels == 1) * train_cost$cfp)
      train_cost_lS <- min(sum(train_cost$cfn[train_labels == 1]), sum(train_cost$cfp[train_labels == 0]))
      train_savings <- ifelse(train_cost_lS != 0, (train_cost_lS - train_cost_fS) / train_cost_lS, 0)
      
      if (train_savings > best_train_savings) {
        best_train_savings <- train_savings
        best_threshold <- th
      }
    }
    
    # Apply threshold to test set
    predictions <- predict(model, dtest_xgb)
    predicted_labels <- ifelse(predictions > best_threshold, 1, 0)
    
    conf_matrix <- confusionMatrix(factor(predicted_labels, levels = c(0, 1)), 
                                   factor(test_labels, levels = c(0, 1)), positive = "1")
    TP <- conf_matrix$table[2, 2]; TN <- conf_matrix$table[1, 1] 
    FP <- conf_matrix$table[2, 1]; FN <- conf_matrix$table[1, 2] 
    
    cost_fS <- sum((test_labels == 1 & predicted_labels == 0) * test_cost$cfn + 
                     (test_labels == 0 & predicted_labels == 1) * test_cost$cfp)
    cost_lS <- min(sum(test_cost$cfn[test_labels == 1]), sum(test_cost$cfp[test_labels == 0]))
    savings_fS <- ifelse(cost_lS != 0, (cost_lS - cost_fS) / cost_lS, 0)
    
    roc_obj <- roc(test_labels, predictions, quiet = TRUE)
    precision_val <- ifelse((TP + FP) == 0, 0, TP / (TP + FP))
    
    all_metrics_rus_xgb[[run_counter]] <- c(
      Accuracy = conf_matrix$overall["Accuracy"], AUC = auc(roc_obj),
      Sensitivity = conf_matrix$byClass["Sensitivity"], Specificity = conf_matrix$byClass["Specificity"],
      F1 = conf_matrix$byClass["F1"], Precision = precision_val, 
      TypeIError = FP / (TN + FP), TypeIIError = FN / (TP + FN), 
      Gmean = sqrt((TN/(FP+TN)) * (TP/(TP+FN))), 
      KS = max(roc_obj$sensitivities - (1 - roc_obj$specificities)), 
      Cost = cost_fS, Savings = savings_fS, Opt_Threshold = best_threshold
    )
    run_counter <- run_counter + 1
  }
}

metrics_matrix_rus_xgb <- do.call(rbind, all_metrics_rus_xgb)
metrics_matrix_rus_xgb[is.na(metrics_matrix_rus_xgb)] <- 0 

average_metrics_rus_xgb <- colMeans(metrics_matrix_rus_xgb)
std_metrics_rus_xgb <- apply(metrics_matrix_rus_xgb, 2, sd)

result_df_rus_xgb <- data.frame(
  Metric = names(average_metrics_rus_xgb),
  Mean = round(average_metrics_rus_xgb, 4),
  SD = round(std_metrics_rus_xgb, 4)
)

print(result_df_rus_xgb)


###########################  SMOTE-XGBoost  #############################
xgb_params_smote <- list(
  objective = "binary:logistic",
  eval_metric = "logloss",
  eta = 0.05,
  max_depth = 6,
  subsample = 0.8,
  colsample_bytree = 0.8
)

all_metrics_smote_xgb <- list()
run_counter <- 1

for (run in 1:10) {
  print(run)
  set.seed(42 * run)
  folds <- createFolds(labels, k = 5, list = TRUE, returnTrain = FALSE)
  
  for (i in seq_along(folds)) {
    #print(i)
    train_index <- unlist(folds[-i]); test_index <- folds[[i]]
    
    train_features <- features[train_index, ]; train_labels <- labels[train_index]
    test_features <- features[test_index, ]; test_labels <- labels[test_index]
    train_cost <- cost[train_index, ]; test_cost <- cost[test_index, ]
    
    # SMOTE
    train_data <- data.frame(train_features, Class = as.factor(train_labels))
    smote_data <- DMwR::SMOTE(Class ~ ., data = train_data, perc.over = 100, perc.under = 200)
    
    train_features_smote <- smote_data[, -ncol(smote_data)]
    train_labels_smote <- as.numeric(as.character(smote_data$Class))
    
    dtrain_xgb <- xgb.DMatrix(data = as.matrix(train_features_smote), label = train_labels_smote)
    dtest_xgb <- xgb.DMatrix(data = as.matrix(test_features))
    
    model <- xgb.train(
      params = xgb_params_smote,
      data = dtrain_xgb,
      nrounds = 100,
      verbose = 0
    )
    
    # Grid search on training set for optimal threshold (Objective: Maximize Savings)
    dtrain_original <- xgb.DMatrix(data = as.matrix(train_features))
    train_preds <- predict(model, dtrain_original)
    
    candidate_thresholds <- seq(0.01, 0.99, by = 0.01)
    best_threshold <- 0.5
    best_train_savings <- -Inf
    
    for (th in candidate_thresholds) {
      train_pred_labels <- ifelse(train_preds > th, 1, 0)
      train_cost_fS <- sum((train_labels == 1 & train_pred_labels == 0) * train_cost$cfn +
                             (train_labels == 0 & train_pred_labels == 1) * train_cost$cfp)
      train_cost_lS <- min(sum(train_cost$cfn[train_labels == 1]), sum(train_cost$cfp[train_labels == 0]))
      train_savings <- ifelse(train_cost_lS != 0, (train_cost_lS - train_cost_fS) / train_cost_lS, 0)
      
      if (train_savings > best_train_savings) {
        best_train_savings <- train_savings
        best_threshold <- th
      }
    }
    
    # Apply threshold to test set
    predictions <- predict(model, dtest_xgb)
    predicted_labels <- ifelse(predictions > best_threshold, 1, 0)
    
    conf_matrix <- confusionMatrix(factor(predicted_labels, levels = c(0, 1)), 
                                   factor(test_labels, levels = c(0, 1)), positive = "1")
    TP <- conf_matrix$table[2, 2]; TN <- conf_matrix$table[1, 1] 
    FP <- conf_matrix$table[2, 1]; FN <- conf_matrix$table[1, 2] 
    
    cost_fS <- sum((test_labels == 1 & predicted_labels == 0) * test_cost$cfn + 
                     (test_labels == 0 & predicted_labels == 1) * test_cost$cfp)
    cost_lS <- min(sum(test_cost$cfn[test_labels == 1]), sum(test_cost$cfp[test_labels == 0]))
    savings_fS <- ifelse(cost_lS != 0, (cost_lS - cost_fS) / cost_lS, 0)
    
    roc_obj <- roc(test_labels, predictions, quiet = TRUE)
    precision_val <- ifelse((TP + FP) == 0, 0, TP / (TP + FP))
    
    all_metrics_smote_xgb[[run_counter]] <- c(
      Accuracy = conf_matrix$overall["Accuracy"], AUC = auc(roc_obj),
      Sensitivity = conf_matrix$byClass["Sensitivity"], Specificity = conf_matrix$byClass["Specificity"],
      F1 = conf_matrix$byClass["F1"], Precision = precision_val, 
      TypeIError = FP / (TN + FP), TypeIIError = FN / (TP + FN), 
      Gmean = sqrt((TN/(FP+TN)) * (TP/(TP+FN))), 
      KS = max(roc_obj$sensitivities - (1 - roc_obj$specificities)), 
      Cost = cost_fS, Savings = savings_fS, Opt_Threshold = best_threshold
    )
    run_counter <- run_counter + 1
  }
}

metrics_matrix_smote_xgb <- do.call(rbind, all_metrics_smote_xgb)
metrics_matrix_smote_xgb[is.na(metrics_matrix_smote_xgb)] <- 0 

average_metrics_smote_xgb <- colMeans(metrics_matrix_smote_xgb)
std_metrics_smote_xgb <- apply(metrics_matrix_smote_xgb, 2, sd)

result_df_smote_xgb <- data.frame(
  Metric = names(average_metrics_smote_xgb),
  Mean = round(average_metrics_smote_xgb, 4),
  SD = round(std_metrics_smote_xgb, 4)
)

print(result_df_smote_xgb)

############################  ROS-LightGBM  #############################
params_ros_lgb <- list(
  objective = "binary",
  metric = "binary_logloss",
  num_leaves = 31,
  learning_rate = 0.05,
  feature_fraction = 0.9
)

all_metrics_ros_lgb <- list()
run_counter <- 1

# 10x 5-fold cross-validation
for (run in 1:10) {
  print(run)
  set.seed(42 * run)
  folds <- createFolds(labels, k = 5, list = TRUE, returnTrain = FALSE)
  
  for (i in seq_along(folds)) {
    # Get train and test indices for current fold
    train_index <- unlist(folds[-i]); test_index <- folds[[i]]
    
    # Split train and test sets
    train_features <- features[train_index, ]; train_labels <- labels[train_index]
    test_features <- features[test_index, ]; test_labels <- labels[test_index]
    train_cost <- cost[train_index, ]; test_cost <- cost[test_index, ]
    
    # Apply random oversampling (ROS) to training set
    train_data <- data.frame(features = I(train_features), label = train_labels)
    minority_class_index <- which(train_data$label == 1)
    majority_class_index <- which(train_data$label == 0)
    n_minority <- length(minority_class_index)
    n_majority <- length(majority_class_index)
    n_to_sample <- n_majority - n_minority
    
    set.seed(42 * run + i) 
    sampled_minority_index <- sample(minority_class_index, n_to_sample, replace = TRUE)
    oversampled_index <- c(majority_class_index, minority_class_index, sampled_minority_index)
    
    oversampled_train_data <- train_data[oversampled_index, ]
    oversampled_train_features <- oversampled_train_data$features
    oversampled_train_labels <- oversampled_train_data$label
    
    # Create lgb.Dataset object
    dtrain <- lgb.Dataset(data = as.matrix(oversampled_train_features), label = oversampled_train_labels)
    
    # LightGBM 
    model <- lgb.train(
      params = params_ros_lgb,
      data = dtrain,
      nrounds = 100,
      verbose = -1
    )
    
    # Grid search on training set for optimal threshold (Objective: Maximize Savings)
    train_preds <- predict(model, as.matrix(train_features))
    
    candidate_thresholds <- seq(0.01, 0.99, by = 0.01)
    best_threshold <- 0.5
    best_train_savings <- -Inf
    
    for (th in candidate_thresholds) {
      train_pred_labels <- ifelse(train_preds > th, 1, 0)
      train_cost_fS <- sum((train_labels == 1 & train_pred_labels == 0) * train_cost$cfn +
                             (train_labels == 0 & train_pred_labels == 1) * train_cost$cfp)
      train_cost_lS <- min(sum(train_cost$cfn[train_labels == 1]), sum(train_cost$cfp[train_labels == 0]))
      train_savings <- ifelse(train_cost_lS != 0, (train_cost_lS - train_cost_fS) / train_cost_lS, 0)
      
      if (train_savings > best_train_savings) {
        best_train_savings <- train_savings
        best_threshold <- th
      }
    }
    
    # Apply threshold to test set
    predictions <- predict(model, as.matrix(test_features))
    predicted_labels <- ifelse(predictions > best_threshold, 1, 0)
    
    # Calculate evaluation metrics
    conf_matrix <- confusionMatrix(factor(predicted_labels, levels = c(0, 1)), 
                                   factor(test_labels, levels = c(0, 1)), positive = "1")
    TP <- conf_matrix$table[2, 2]; TN <- conf_matrix$table[1, 1] 
    FP <- conf_matrix$table[2, 1]; FN <- conf_matrix$table[1, 2] 
    
    cost_fS <- sum((test_labels == 1 & predicted_labels == 0) * test_cost$cfn + 
                     (test_labels == 0 & predicted_labels == 1) * test_cost$cfp)
    cost_lS <- min(sum(test_cost$cfn[test_labels == 1]), sum(test_cost$cfp[test_labels == 0]))
    savings_fS <- ifelse(cost_lS != 0, (cost_lS - cost_fS) / cost_lS, 0)
    
    roc_obj <- roc(test_labels, predictions, quiet = TRUE)
    precision_val <- ifelse((TP + FP) == 0, 0, TP / (TP + FP))
    
    # results
    all_metrics_ros_lgb[[run_counter]] <- c(
      Accuracy = conf_matrix$overall["Accuracy"], AUC = auc(roc_obj),
      Sensitivity = conf_matrix$byClass["Sensitivity"], Specificity = conf_matrix$byClass["Specificity"],
      F1 = conf_matrix$byClass["F1"], Precision = precision_val, 
      TypeIError = FP / (TN + FP), TypeIIError = FN / (TP + FN), 
      Gmean = sqrt((TN/(FP+TN)) * (TP/(TP+FN))), 
      KS = max(roc_obj$sensitivities - (1 - roc_obj$specificities)), 
      Cost = cost_fS, Savings = savings_fS, Opt_Threshold = best_threshold
    )
    run_counter <- run_counter + 1
  }
}

metrics_matrix_ros_lgb <- do.call(rbind, all_metrics_ros_lgb)
metrics_matrix_ros_lgb[is.na(metrics_matrix_ros_lgb)] <- 0 

average_metrics_ros_lgb <- colMeans(metrics_matrix_ros_lgb)
std_metrics_ros_lgb <- apply(metrics_matrix_ros_lgb, 2, sd)

result_df_ros_lgb <- data.frame(
  Metric = names(average_metrics_ros_lgb),
  Mean = round(average_metrics_ros_lgb, 4),
  SD = round(std_metrics_ros_lgb, 4)
)

print(result_df_ros_lgb)

########################  RUS-LightGBM  #############################

# Model parameters
params_rus_lgb <- list(
  objective = "binary",
  metric = "binary_logloss",
  num_leaves = 31,
  learning_rate = 0.05,
  feature_fraction = 0.9
)

all_metrics_rus_lgb <- list()
run_counter <- 1

# 10x 5-fold cross-validation
for (run in 1:10) {
  set.seed(42 * run)
  folds <- createFolds(labels, k = 5, list = TRUE, returnTrain = FALSE)
  
  for (i in seq_along(folds)) {
    train_index <- unlist(folds[-i]); test_index <- folds[[i]]
    
    train_features <- features[train_index, ]; train_labels <- labels[train_index]
    test_features <- features[test_index, ]; test_labels <- labels[test_index]
    train_cost <- cost[train_index, ]; test_cost <- cost[test_index, ]
    
    # Apply random undersampling (RUS) to training set
    train_data <- data.frame(features = I(train_features), label = train_labels)
    minority_class_index <- which(train_data$label == 1)
    majority_class_index <- which(train_data$label == 0)
    n_minority <- length(minority_class_index)
    
    set.seed(42 * run + i) 
    sampled_majority_index <- sample(majority_class_index, n_minority)
    undersampled_index <- c(minority_class_index, sampled_majority_index)
    
    undersampled_train_data <- train_data[undersampled_index, ]
    undersampled_train_features <- undersampled_train_data$features
    undersampled_train_labels <- undersampled_train_data$label

    dtrain <- lgb.Dataset(data = as.matrix(undersampled_train_features), label = undersampled_train_labels)
    
    #  LightGBM 
    model <- lgb.train(
      params = params_rus_lgb,
      data = dtrain,
      nrounds = 100,
      verbose = -1
    )
    
    # Grid search on training set for optimal threshold (Objective: Maximize Savings)
    train_preds <- predict(model, as.matrix(train_features))
    
    candidate_thresholds <- seq(0.01, 0.99, by = 0.01)
    best_threshold <- 0.5
    best_train_savings <- -Inf
    
    for (th in candidate_thresholds) {
      train_pred_labels <- ifelse(train_preds > th, 1, 0)
      train_cost_fS <- sum((train_labels == 1 & train_pred_labels == 0) * train_cost$cfn +
                             (train_labels == 0 & train_pred_labels == 1) * train_cost$cfp)
      train_cost_lS <- min(sum(train_cost$cfn[train_labels == 1]), sum(train_cost$cfp[train_labels == 0]))
      train_savings <- ifelse(train_cost_lS != 0, (train_cost_lS - train_cost_fS) / train_cost_lS, 0)
      
      if (train_savings > best_train_savings) {
        best_train_savings <- train_savings
        best_threshold <- th
      }
    }
    
    # Apply threshold to test set
    predictions <- predict(model, as.matrix(test_features))
    predicted_labels <- ifelse(predictions > best_threshold, 1, 0)
    
    # Calculate evaluation metrics
    conf_matrix <- confusionMatrix(factor(predicted_labels, levels = c(0, 1)), 
                                   factor(test_labels, levels = c(0, 1)), positive = "1")
    TP <- conf_matrix$table[2, 2]; TN <- conf_matrix$table[1, 1] 
    FP <- conf_matrix$table[2, 1]; FN <- conf_matrix$table[1, 2] 
    
    cost_fS <- sum((test_labels == 1 & predicted_labels == 0) * test_cost$cfn + 
                     (test_labels == 0 & predicted_labels == 1) * test_cost$cfp)
    cost_lS <- min(sum(test_cost$cfn[test_labels == 1]), sum(test_cost$cfp[test_labels == 0]))
    savings_fS <- ifelse(cost_lS != 0, (cost_lS - cost_fS) / cost_lS, 0)
    
    roc_obj <- roc(test_labels, predictions, quiet = TRUE)
    precision_val <- ifelse((TP + FP) == 0, 0, TP / (TP + FP))
    
    # results
    all_metrics_rus_lgb[[run_counter]] <- c(
      Accuracy = conf_matrix$overall["Accuracy"], AUC = auc(roc_obj),
      Sensitivity = conf_matrix$byClass["Sensitivity"], Specificity = conf_matrix$byClass["Specificity"],
      F1 = conf_matrix$byClass["F1"], Precision = precision_val, 
      TypeIError = FP / (TN + FP), TypeIIError = FN / (TP + FN), 
      Gmean = sqrt((TN/(FP+TN)) * (TP/(TP+FN))), 
      KS = max(roc_obj$sensitivities - (1 - roc_obj$specificities)), 
      Cost = cost_fS, Savings = savings_fS, Opt_Threshold = best_threshold
    )
    run_counter <- run_counter + 1
  }
}

metrics_matrix_rus_lgb <- do.call(rbind, all_metrics_rus_lgb)
metrics_matrix_rus_lgb[is.na(metrics_matrix_rus_lgb)] <- 0 

average_metrics_rus_lgb <- colMeans(metrics_matrix_rus_lgb)
std_metrics_rus_lgb <- apply(metrics_matrix_rus_lgb, 2, sd)

result_df_rus_lgb <- data.frame(
  Metric = names(average_metrics_rus_lgb),
  Mean = round(average_metrics_rus_lgb, 4),
  SD = round(std_metrics_rus_lgb, 4)
)

print(result_df_rus_lgb)
##########################  Final Results Compilation  ##########################
# Create a list containing all model results

model_results <- list(
  lr = colMeans(metrics_matrix_lr),                     
  rf = colMeans(metrics_matrix_rf),                     
  xgb = colMeans(metrics_matrix_xgb),                    # Standard XGBoost
  rosxgb = colMeans(metrics_matrix_ros_xgb),             # ROS-XGBoost
  rusxgb = colMeans(metrics_matrix_rus_xgb),             # RUS-XGBoost
  smotexgb = colMeans(metrics_matrix_smote_xgb),         # SMOTE-XGBoost
  ccsxgb = colMeans(metrics_matrix_ccs_xgb),
  lgb = colMeans(metrics_matrix_lgb),                    # Standard LightGBM
  roslgb = colMeans(metrics_matrix_ros_lgb),             # ROS-LightGBM
  ruslgb = colMeans(metrics_matrix_rus_lgb),             # RUS-LightGBM
  smotelgb = colMeans(metrics_matrix_smote_lgb),         # SMOTE-LightGBM
  ccslgb = colMeans(metrics_matrix_ccs_lgb),
  idcsxgb = colMeans(metrics_matrix_idcs_xgb),               
  idcslgb = colMeans(metrics_matrix_idcs_lgb)            
)

# Convert list to dataframe
results_df <- as.data.frame(do.call(rbind, model_results))

# Remove Opt_Threshold column
if ("Opt_Threshold" %in% colnames(results_df)) {
  results_df <- results_df[, -which(colnames(results_df) == "Opt_Threshold")]
}

# Format with 4 decimal places
options(scipen = 999)
results_df_final <- round(results_df, 4)

print(results_df_final)

# Save final results to CSV
write.csv(results_df_final, file = "kaggle_result_final.csv")
