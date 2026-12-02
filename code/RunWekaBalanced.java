package code;

import weka.classifiers.evaluation.Evaluation;
import weka.classifiers.trees.J48;
import weka.classifiers.trees.RandomForest;
import weka.core.Instances;
import weka.core.SerializationHelper;
import weka.core.converters.ConverterUtils.DataSource;
import weka.filters.Filter;
import weka.filters.supervised.instance.SMOTE;

import java.util.Random;

public class RunWekaBalanced {
    public static void main(String[] args) {
        try {
            System.out.println("Loading training data...");
            DataSource source = new DataSource("code/train.arff");
            Instances data = source.getDataSet();
            if (data.classIndex() == -1)
                data.setClassIndex(data.numAttributes() - 1);

            System.out.println("Applying SMOTE to balance classes...");
            SMOTE smote = new SMOTE();
            smote.setInputFormat(data);
            Instances balancedData = Filter.useFilter(data, smote);

            long startTime = System.currentTimeMillis();

            // 1. Decision Tree (J48) -> DECISIONTREE binary model
            System.out.println("Training J48 Decision Tree on Balanced Data...");
            J48 tree = new J48();
            tree.buildClassifier(balancedData);
            
            SerializationHelper.write("DECISIONTREE", tree);
            System.out.println("Saved model binary: DECISIONTREE");

            Evaluation evalTree = new Evaluation(balancedData);
            evalTree.crossValidateModel(tree, balancedData, 10, new Random(1));
            System.out.println("=== J48 Decision Tree (Balanced) 10-Fold CV Results ===");
            System.out.println(evalTree.toSummaryString());
            System.out.println(evalTree.toClassDetailsString());

            long treeTime = System.currentTimeMillis() - startTime;
            System.out.println("Decision Tree Build & Eval Time: " + treeTime + " ms");

            // 2. Random Forest -> RANDOMFOREST binary model
            System.out.println("\nTraining Random Forest on Balanced Data...");
            long rfStartTime = System.currentTimeMillis();
            
            RandomForest rf = new RandomForest();
            rf.buildClassifier(balancedData);
            
            SerializationHelper.write("RANDOMFOREST", rf);
            System.out.println("Saved model binary: RANDOMFOREST");

            Evaluation evalRf = new Evaluation(balancedData);
            evalRf.crossValidateModel(rf, balancedData, 10, new Random(1));
            System.out.println("=== Random Forest (Balanced) 10-Fold CV Results ===");
            System.out.println(evalRf.toSummaryString());
            System.out.println(evalRf.toClassDetailsString());

            long rfTime = System.currentTimeMillis() - rfStartTime;
            System.out.println("Random Forest Build & Eval Time: " + rfTime + " ms");

        } catch (Exception e) {
            e.printStackTrace();
        }
    }
}
