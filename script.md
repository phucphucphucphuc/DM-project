# Presentation Script: Predicting Heart Disease (J48 vs Random Forest)

**Speakers:** Phuc (slides 1–5) · Quan (slides 6–11)
**Length:** about 12–14 minutes plus questions

---

## Slide 1: Title *(Phuc, ~0:30)*

Good morning, everyone. We are Phuc and Quan, and today we present our IT160IU Data Mining project: predicting heart disease with a decision tree and a random forest.

## Slide 2: Goal and 4 steps *(Phuc, ~1:15)*

Our goal was to build a complete data mining framework that goes from a raw medical CSV to a trained, evaluated classifier.

We followed four steps. Step 1 is preprocessing: cleaning, splitting 80/20, and exporting CSV and ARFF files. Step 2 is the baseline, a J48 decision tree in Weka. Step 3 is the improvement, a Random Forest. Step 4 is a rigorous evaluation with 10-fold cross-validation.

We used Python for data preparation and Java with Weka for modelling. I will cover steps 1 and the data, then Quan will take over for the models and results.

## Slide 3: The dataset *(Phuc, ~1:30)*

The dataset has 10,000 patient records and 21 attributes: 20 clinical and lifestyle features, such as age, blood pressure, cholesterol, BMI and stress level, plus one target, Heart Disease Status.

The target is imbalanced. About 45% of patients have heart disease and 55% do not, as the pie chart shows. This matters because accuracy alone can hide weak performance on the minority class, so we also report precision, recall and kappa.

## Slide 4: Cleaning *(Phuc, ~1:30)*

Here is the core of our `preprocess.py`. We drop duplicates, and then loop over every column. Numeric columns get missing values filled with the mean, and categorical columns with the mode.

The report also describes capping extreme outliers at the 1.5×IQR boundaries. The dataset had no duplicates.

## Slide 5: Split and ARFF *(Phuc, ~1:30)*

We split the data 80/20 with a fixed random seed of 42, giving 8,000 training rows and 2,000 test rows. We used stratification so both sets keep the same class ratio.

Weka reads ARFF, so we wrote a converter in Python. It writes the header, with numeric or nominal attributes, and then the data rows. We chose Python over Java here because pandas and simple string formatting make this much easier.

*Transition:* Now Quan will explain the models.

## Slide 6: Two models *(Quan, ~1:15)*

Thanks, Phuc. We compared two classifiers.

J48 is Weka's version of C4.5. It is our baseline because it is a single tree that is easy to interpret and fast to train.

Random Forest is our improvement. It builds 100 trees using bagging and random feature selection, then takes a majority vote. That reduces variance, which suits noisy, imbalanced medical data.

## Slide 7: Training in Weka *(Quan, ~1:30)*

This is `RunWeka.java`. We load `train.arff`, set the last attribute as the class, and build the J48 tree. We serialize it with `SerializationHelper` into a binary file called DECISIONTREE.

We then evaluate with 10-fold cross-validation using a fixed seed. The same pattern is repeated for Random Forest, which is saved as RANDOMFOREST. So the output is two binary model files, both evaluated the same way.

## Slide 8: Accuracy *(Quan, ~1:30)*

Here are the main results. J48 reaches 74.86% accuracy and Random Forest reaches 80.00%, an improvement of 5.14 percentage points.

In counts, Random Forest classifies 6,400 of the 8,000 training instances correctly, against 5,989 for J48. That is 411 more correct predictions.

## Slide 9: Other metrics *(Quan, ~1:30)*

Accuracy is not the whole story. Precision goes from 0.76 to 0.82, recall from 0.72 to 0.78, and kappa from 0.49 to 0.59.

Recall is especially important in diagnosis, because a missed patient is the costly mistake. Kappa shows the forest agrees with the true labels much better than chance.

## Slide 10: Trade-off *(Quan, ~1:15)*

The cost is time. J48 takes about 3.8 seconds and Random Forest about 44.3 seconds, roughly 11.5 times longer.

We think this is acceptable: training happens once, clinical settings have the compute, and the accuracy gain can affect patient outcomes.

## Slide 11: Conclusions *(Quan then Phuc, ~1:15)*

**Quan:** We built a pipeline from raw CSV to two serialized Weka models. Random Forest beat the baseline on every metric we measured.

**Phuc:** The main lessons were that CSV and ARFF formats must match exactly, that ensembles trade time for accuracy, and that recall matters most in diagnosis. Thank you. We are happy to take questions.

---

## Fix before presenting

These numbers or claims in the report do not match each other or the code. Fix them in the slides or be ready to explain them.

1. **Denominator.** The report says 5,989/10,000 and 6,400/10,000 correct. Cross-validation ran on `train.arff`, which has 8,000 rows. 5,989/8,000 = 74.86% and 6,400/8,000 = 80.00%, so the slides use 8,000.
2. **Time ratio.** The report says 10.3× in one place. 44,323 / 3,844 = 11.5× (the report's +1053% agrees with 11.5×). The slides use 11.5×.
3. **Preprocessing mismatch.** The report describes one-hot encoding, min-max normalization, outlier capping and feature selection. The submitted `preprocess.py` only drops duplicates, fills missing values, splits and writes ARFF. Either add those steps to the script or remove them from the report. The slides show only what the script does, apart from the outlier line.
4. **Appendix code.** The report's appendix snippets (`get_dummies`, `setNumTrees(100)`, `noist`) differ from the actual `RunWeka.java`. Use the real code.
5. **Class balance.** An accuracy of exactly 80.00% equals what a model that always predicts the majority class would get *if* the data were 80/20. Check the real class distribution in `heart_disease.csv` and the per-class precision and recall in the Weka output, so you can answer if asked.

## Likely questions

- **Why Random Forest?** It averages many trees, which lowers variance and overfitting on noisy data.
- **Why 10-fold CV?** Every record is used for both training and testing across folds, giving a more reliable estimate than one split.
- **Why is recall important here?** A false negative is a sick patient who is missed.
- **What about `test.arff`?** It is held out and can be used for a final check of the saved models.
- **What would you do next?** Inspect Random Forest feature importance, tune the number of trees, and try cost-sensitive learning for the imbalance.
