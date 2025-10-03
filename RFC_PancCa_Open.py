import glob
from time import sleep
import time
import datetime
import os
import sys
import shutil
from PIL import Image, ImageOps
import numpy as np
import cv2
import csv
import math
import statistics
import codecs as cd
import pandas as pd
from time import perf_counter
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.metrics import recall_score
from sklearn.metrics import accuracy_score
from sklearn import metrics
from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score
from matplotlib import pyplot as plt
import pydotplus
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import export_graphviz
from six import StringIO
import seaborn as sns

Image.MAX_IMAGE_PIXELS = 10000000000

RFC_iteration = 500
caprob_list = [0.7]
threshold_list = [0.4]
rfc_est = 100
depth = 4
depth_list = [5]
predthre = 0.5
recall = 0
progress = 10
progress_million = 1000
k_neighbors = 5
clusterstatistics = False
RFC = True
trainresult = False
judge_by_max = True
TTS = False #traintest split
omit = True
excludeNAC = True
excludelaterelap = True
include5yrDFS = True # if True DFS limited to 5 year or longer
validationdata = False # if True exclude late relap cases for valid data as well
AUCsum = True
multiple_csvs = False
dropduplicate = True
decisiontree = True
train = True
testa = True
validate = True
do_clusterplot = True

datetoday = str('{0:%Y%m%d}'.format(datetime.datetime.now()))
start_time = str('{0:%Y%m%d%H%M}'.format(datetime.datetime.now()))

eventint = 0
event1 = 'rec24'

eventlist = [event1]
classname = ['no_'+ event1, event1]
event = eventlist[eventint]
shisetsu = [] #Specify institute names
shisetsu2 = [] #Specify institute names
hospid = 3 #Specify institute id
hosp = shisetsu[hospid]
hosp2 = shisetsu2[hospid]
root_dir = "" #Specify your folder
root_dir2 = "" #Specify your folder
inferresult_dir = root_dir + 'inferresult//'
inferresult_dir2 = root_dir2 + 'inferresult//'
savedir = root_dir2 + 'RFCresults//' + event + "_" + datetoday + "//"
lpf_dir = root_dir + "lpf_images//"
lpf_dir2 = root_dir2 + "lpf_images//"
cluster_dir = root_dir + 'clusters//'
tilecounts_dir = root_dir + 'tile_counts//'
log_dir = root_dir2 + 'log//'
directories = [inferresult_dir, savedir, tilecounts_dir, log_dir]
for directory in directories:
    if not os.path.isdir(directory):
        os.mkdir(directory)
today = str(datetime.date.today()).replace('-', '')
masterfile = root_dir + "" #Specify your masterfile
loadfile = inferresult_dir + "" #Specify your loadfile

masterfile2 = root_dir2 + "" #Specify your masterfile2
dfmaster2 = pd.read_csv(masterfile2, encoding='CP932', dtype={'case': str}) # load master including outcome

rs_list = [0,1,2,3,4]
targetclusters = []#Specify your target clusters
TLclass = [['norelap', 'relap'], ['alive', 'dead'], ['nonMut', 'mut'], ['liver', 'nometa']]
testint = 1
status = ["train", "test"] # 0 1
testvalid = ["test", "valid"]
RFClogname = root_dir2 + "RFCLog_" + event + '_' + datetoday + ".csv"

lpfimages = glob.glob(lpf_dir + "*.jpg")
caselist = []
for i in lpfimages:
    basename = os.path.basename(i).split('_')[0].split('G')[1]
    caselist.append(basename)
pathIDs = sorted(set(caselist))
print('pathIDs:', pathIDs)

lpfimages = glob.glob(lpf_dir2 + "*.jpg")
caselist = []
for i in lpfimages:
    basename = os.path.basename(i).split('_')[0].split(hosp2)[1]
    caselist.append(basename)
pathIDsv = sorted(set(caselist))
print('pathIDsv:', pathIDsv)

cluster_index = []
clusters = glob.glob(cluster_dir + "*")
for cluster in clusters:
    cluster_index.append(os.path.basename(cluster))

feature_name = []
for cluster in cluster_index:
    feature_name.append("cluster " + cluster)
    feature_name.append(cluster + ' (%)')
    feature_name.append(cluster + ' ave_prob')

columns = [] #Specify column names
columns_stat = []#Specify column names
features_X = np.array(feature_name)
mastercolumn = []#Specify column names

# COUNTER ####################################### COUNTER ######################################
def set_column():
    cluster_index = []
    clusters = glob.glob(cluster_dir + "*")
    for cluster in clusters:
        cluster_index.append(os.path.basename(cluster))
    columnname = ["case", "totaltiles", "tumortiles"]
    for cluster in cluster_index:
        columnname.append("cluster " + cluster)
        columnname.append(cluster + ' (%)')
        columnname.append(cluster + ' ave_prob')
    return columnname

def TTS1(df, i):
    X = df.index.tolist()
    y = df[event].tolist()
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.3, random_state=i)
    list01 = []
    for j in X:
        if j in X_train:
            list01.append(0)
        else:
            list01.append(1)
    df['TEST'] = list01
    return df

def auc_calculator(X, y, iteration, est, depth, predthre):
    aucs = []
    recalls = []
    start_time = perf_counter()
    for i in range(iteration):
        X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.3,
                                                            random_state=i)
        sm = SMOTE(k_neighbors=k_neighbors, random_state=0)
        X_res, y_res = sm.fit_resample(X_train, y_train)
        clf = RandomForestClassifier(max_depth=depth, n_estimators=est)
        clf = clf.fit(X_res, y_res)
        y_pred = (clf.predict_proba(X_test)[:, 0] < predthre).astype(int)
        fpr, tpr, thresholds = metrics.roc_curve(y_test, y_pred, pos_label=1)
        auc = metrics.auc(fpr, tpr)
        auc_case = [i, auc]
        recall_case = [i, tpr[1]]
        for a in auc_case:
            aucs.append(a)
        for b in recall_case:
            recalls.append(b)
        if not i == 0 and i % progress == 0:
            progress_bar(i, iteration, progress, start_time, "AUC calculation")
    return aucs, recalls

def rfc(X, y, top20, test_X, i, est, depth, top5list, rfccolumn):
    probability = np.array([])
    importance_list = np.array([])
    np_test_X = np.array(test_X).reshape(1, (len(rfccolumn)))
    for toprs in top20:
        X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.3, random_state=toprs)
        sm = SMOTE(k_neighbors=k_neighbors, random_state=0)
        X_res, y_res = sm.fit_resample(X_train, y_train)
        clf = RandomForestClassifier(max_depth=depth, n_estimators=est)
        clf = clf.fit(X_res, y_res)
        y_pred = (clf.predict_proba(np_test_X))
        probability = np.append(probability, (y_pred[:, 1]))
        if i == 0:
            importances = feature_importance_graph(clf, toprs)
            importance_list = np.append(importance_list, importances)
    if i == 0:
        top5_importance = average_importance_graph(importance_list, rfccolumn)
        top5list.append(top5_importance)
    max_prob = np.max(probability)
    ave_prob = np.mean(probability)
    return max_prob, ave_prob, top5list

def top_rs(aucs, number):
    np_aucs = np.array(aucs).reshape(-1, 2)
    np_arg_aucs = np_aucs[np.argsort(np_aucs[:, 1])[::-1]]
    top_20_rs_list = []
    for i in range(number):
        top_20_rs_list.append(int(np_arg_aucs[i].tolist()[0]))
    return top_20_rs_list

def average_importance_graph(importance_list, rfccolumn):
    importance_list_reshape = importance_list.reshape(-1, len(features_X))
    average_importance = np.average(importance_list_reshape, axis=0)
    average_indices = np.argsort(average_importance)
    rfccolumn = np.array(rfccolumn)
    plt.figure(dpi=300)
    plt.title('Average Importance')
    plt.barh(range(len(average_indices)), average_importance[average_indices], color='g', align='center')
    plt.yticks(range(len(average_indices)), features_X[average_indices], fontsize=4)
    plt.xlabel('Relative Importance')
    plt.savefig(savename + 'average_importance.png')
    plt.close()
    return rfccolumn[average_indices[::-1][0:5]].tolist()

def feature_importance_graph(clf, toprs):
    plt.figure(dpi=300)
    importances = clf.feature_importances_
    indices = np.argsort(importances)
    plt.title('Feature Importance')
    plt.barh(range(len(indices)), importances[indices], color='b', align='center')
    plt.yticks(range(len(indices)), features_X[indices], fontsize=4)
    plt.xlabel('Relative Importance')
    plt.savefig(savename + str(toprs)+'_importance.png')
    plt.close()
    return importances

def roc_plot(test_y, max_list, status):
    fpr, tpr, thresholds = roc_curve(test_y, max_list, pos_label=1)
    plt.figure()
    plt.plot(fpr, tpr, marker='o')
    plt.xlabel('FPR: False positive rate')
    plt.ylabel('TPR: True positive rate')
    plt.grid()
    auc = roc_auc_score(test_y, max_list)
    plt.text(0.7, 0.3, str('{:.4g}'.format(auc)))
    plt.savefig(savename + status + '_roc_curve.png')
    plt.close()
    return auc, fpr, tpr

def rocsum_plot(auc_list, fpr_list, tpr_list, depth, st):
    plt.figure()
    plt.xlabel('FPR: False positive rate')
    plt.ylabel('TPR: True positive rate')
    max_auc = max(auc_list)
    min_auc = min(auc_list)
    ave_auc = sum(auc_list)/len(auc_list)
    for i in range(len(auc_list)):
        plt.plot(fpr_list[i], tpr_list[i], marker='o')
        plt.grid()
    plt.text(0.7, 0.3, "min AUC: " + str('{:.4g}'.format(min_auc)))
    plt.text(0.7, 0.35, "max AUC: " + str('{:.4g}'.format(max_auc)))
    plt.text(0.7, 0.4, "ave AUC: " + str('{:.4g}'.format(ave_auc)))
    plt.savefig(root_dir2 + 'RFCresults//' + st + '_' + hosp + '_depth' + str(depth) + '_roc_curve.png')
    plt.close()

def statcluster(pathIDs):
    dfst = pd.read_csv(loadfile, index_col=0)
    for case in pathIDs:
        clusternumber = []
        case1 = str(int(case))
        dfcase = dfst.query('case == ' + case1)
        for cluster in cluster_index:
            clusternumber.append(len(dfcase.query('pred == "' + cluster + '"')))
        clusternumber = np.array(clusternumber)
        np_cluster_index = np.array(cluster_index)
        indices = np.array(range(len(clusternumber))[::-1])
        plt.figure(dpi=300)
        plt.title('Tile number: ' + case1)
        plt.barh(range(len(indices)), clusternumber[indices], color='b', align='center')
        plt.yticks(range(len(indices)), np_cluster_index[indices], fontsize=4)
        plt.xlabel('number of tiles')
        plt.savefig(tilecounts_dir + str(case) + '_tile_counts.png')
        plt.close()

def shukei(dfsh, proba):
    total_tiles = len(dfsh)
    tumorcount = 0
    for data in zip(dfsh['pred'], dfsh['prob']):
        tumorcount += 1
        proba[cluster_index.index(data[0])].append(data[1])
    return proba, total_tiles, tumorcount

def analysis(proba, total_tiles, tumorcount, case):
    total_tumor_count = sum(len(v) for v in proba)
    datasum = []
    datasum.append(case)
    datasum.append(total_tiles)
    datasum.append(tumorcount)
    for cluster_data in proba:
        number = len(cluster_data)
        if not number == 0:
            average = sum(cluster_data)/number
            proportion = len(cluster_data)/total_tumor_count*100
        else:
            average, proportion = 0, 0
        datalist = [number, proportion, average]
        for i in datalist:
            datasum.append(i)
    return datasum

def concatcsvs(csvs):
    for i,csv in enumerate(csvs):
        if i == 0:
            df1 = pd.read_csv(csvs[i], index_col=0, dtype={'case': str})
            df2 = pd.read_csv(csvs[i+1], index_col=0, dtype={'case': str})
            newdf = pd.concat([df1, df2], axis=0)
        elif i > len(csvs)-2:
            pass
        else:
            df1 = pd.read_csv(csvs[i+1], index_col=0, dtype={'case': str})
            newdf = pd.concat([df1, newdf], axis=0)
    newdf = newdf.sort_values('case')
    if dropduplicate:
        finaldf = newdf.drop_duplicates(subset='path')
    merged_df_path = "" #Specify your save path
    finaldf.to_csv(merged_df_path)
    return newdf

def treeimage(top5_test_df_X, top5, test_y, depth, file_name):
    clf = DecisionTreeClassifier(max_depth=depth)
    clf = clf.fit(top5_test_df_X, test_y)
    dot = StringIO()
    export_graphviz(clf, out_file=dot, feature_names=top5, class_names=classname, filled=True, rounded=True,)
    graph = pydotplus.graph_from_dot_data(dot.getvalue())
    graph.progs = {'dot': u"C:\\Program Files\\Graphviz\\bin\\dot.exe"}
    graph.write_png(savename + "test_summary_" + file_name + "_graph.png")

def caseselect(dfmerge, ctv):
    if omit:
        dfmerge = dfmerge.query('omit == 0')
    if excludeNAC:
        dfmerge = dfmerge.query('neo2c == 0')
    if excludelaterelap:
        if not ctv == 'valid' or ctv == 'valid' and validationdata:
            if include5yrDFS:
                df_norelap = dfmerge.query('rec == 0 & dftime > 60')
            else:
                df_norelap = dfmerge.query('rec == 0')
            df_rec = dfmerge.query(event + ' == 1')
            dfmerge = pd.concat([df_norelap, df_rec], axis=0)
            dfmerge = dfmerge.sort_values('case')
    return dfmerge

def twodplot(df, savename, name):
    fig, ax = plt.subplots(1, 1)
    plt.figure(dpi=300)
    df = df[~((df["rec"] == 0) & (df["dftime"] < 24))]
    plt.xlim(0, 60)
    plt.xticks([12, 24, 36, 48, 60])

    ax = sns.scatterplot(data=df, x="dftime", y="max", hue="rec", size="tumortiles", sizes=(20, 200))
    plt.legend(bbox_to_anchor=(1.3, 1), loc='upper right')
    plt.xlabel("dftime (month)")
    plt.savefig(savename + name + '_' + 'score-dftime.png')
    plt.close(fig)

def clusterplot(df, folder, tv):
    df = df[~((df["rec"] == 0) & (df["dftime"] < 24))]
    for target in targetclusters:
        fig, ax = plt.subplots(1, 1)
        plt.figure(dpi=300)
        # yaxislimit = 10
        # plt.ylim(0, yaxislimit)
        plt.xlim(0, 60)
        ax = sns.scatterplot(data=df, x="dftime", y=target + ' (%)', hue="rec", size="cluster " + target, sizes=(20, 200))
        plt.legend(bbox_to_anchor=(1.3, 1), loc='upper right', frameon=False)
        plt.xticks([12, 24, 36, 48, 60])
        plt.ylabel("cluster: " + target + ' (%)')
        plt.xlabel("dftime (month)")
        plt.savefig(folder + '//cluster ' + target + '_' + tv + '_dftime.png')
        plt.close(fig)

# ######################## COUNTER ######################################
if RFC:
    for depth in depth_list:
        auc_list_t, fpr_list_t, tpr_list_t, auc_list_v, fpr_list_v, tpr_list_v = [], [], [], [], [], []
        for caprob in caprob_list:
            for prob_threshold in threshold_list:
                for rs in rs_list:
                    file_name = "RFCiter-" + str(RFC_iteration) + "_ProbThresh-" + str(
                        prob_threshold) + "_caprob-" + str(caprob) + "_est-" + str(rfc_est) \
                                + "_depth-" + str(depth) + "_predthre-" + str(predthre) + "_recall-" + str(
                        recall) + "_judgebymax-" + str(judge_by_max) + '_rs' + str(rs)
                    savename = savedir + file_name + "//"
                    os.mkdir(savename)
                    if train:
                        columnname = set_column()
                        df = dforiginal # load cluster_inferred.csv
                        dfmaster = pd.read_csv(masterfile, encoding='CP932', dtype={'case': str}) # load master including outcome
                        alllists = []
                        start_time = perf_counter()
                        for i, case in enumerate(pathIDs):
                            case1 = str(int(case))
                            dfsh = df.query('case == ' + case1)
                            dfsh = dfsh.query('caprob > ' + str(caprob) + ' & prob > ' + str(prob_threshold))
                            proba = [[] for i in range(len(cluster_index))]
                            proba, total_tiles, tumorcount = shukei(dfsh, proba)
                            anadata = analysis(proba, total_tiles, tumorcount, case)
                            alllists.append(anadata)
                        df = pd.DataFrame(alllists)
                        df = df.set_axis(columnname, axis=1)
                        df = df.set_index('case')
                        dfmerge = pd.merge(dfmaster, df, left_on='case', right_index=True)
                        dfmerge = caseselect(dfmerge, 'traintest')
                        df = TTS1(dfmerge, rs)
                        df.to_csv(root_dir + 'test.csv')
                        dftrain, dftest = df.query('TEST == 0'), df.query('TEST == 1')
                        traincases, testcases = dftrain.index.tolist(), dftest.index.tolist()
                        traintruth, testtruth = dftrain[eventlist[eventint]].to_list(), dftest[eventlist[eventint]].to_list()
                        rfccolumn = columnname
                        del rfccolumn[:3]
                        dftrain = dftrain.reset_index()
                        df_X = dftrain[rfccolumn]
                        X = df_X.values
                        y = traintruth
                        aucs, recalls = auc_calculator(X, y, RFC_iteration, rfc_est, depth, predthre)  # list of AUC of RFC for 500 times
                        if not recall == 0:
                            top_20 = top_rs(recalls, 20) # list of TOP 20 random states recall
                        else:
                            top_20 = top_rs(aucs, 20) # list of TOP 20 random states AUC

                        top5list = []
                        if trainresult:
                            max_list = []
                            ave_list = []
                            start_time = perf_counter()
                            for i in range(len(X)):
                                max_prob, ave_prob, top5 = rfc(X, y, top_20, X[i], i, rfc_est, depth, top5list, rfccolumn)  # RFC for train
                                max_list.append(max_prob)
                                ave_list.append(ave_prob)
                                if not i == 0 and i % progress == 0:
                                    progress_bar(i, len(X), progress, start_time, "RFC (training data)")
                            train_df_summary = df_X.assign(case=traincases, truth=y, max=max_list, ave=ave_list)
                            sort_test_df_summary = train_df_summary.sort_values("max")
                            sort_test_df_summary.to_csv(savename + "train_summary_" + file_name + ".csv")
                            if judge_by_max:
                                judge_list = max_list
                            else:
                                judge_list = ave_list
                            auc_train, fpr, tpr = roc_plot(y, judge_list, "train")

                        else:
                            auc_train = "not done"
                    if testa:
                        dftest = dftest.reset_index()
                        test_df_X = dftest[rfccolumn]
                        test_X = test_df_X.values
                        test_y = testtruth
                        max_list = []
                        ave_list = []
                        top5list = []
                        start_time = perf_counter()
                        for i in range(len(test_X)):
                            max_prob, ave_prob, top5 = rfc(X, y, top_20, test_X[i], i, rfc_est, depth, top5list, rfccolumn) # RFC for test
                            max_list.append(max_prob)
                            ave_list.append(ave_prob)
                            if not i == 0 and i % progress == 0:
                                progress_bar(i, len(test_X), progress, start_time, "RFC (test data)")
                        test_df_summary = dftest.assign(case=testcases, truth=test_y,
                                                           max=max_list, ave=ave_list)
                        twodplot(test_df_summary, savename, 'test')
                        sort_test_df_summary = test_df_summary.sort_values("max")
                        sort_test_df_summary.to_csv(savename + "test_summary_" + file_name + ".csv")
                        if decisiontree:
                            top5_test_df_X = test_df_X[top5[0]]
                            treeimage(top5_test_df_X, top5[0], test_y, depth, file_name)
                        if judge_by_max:
                            judge_list = max_list
                        else:
                            judge_list = ave_list
                        auc_test, fpr, tpr = roc_plot(test_y, judge_list, "test")
                        auc_list_t.append(auc_test)
                        fpr_list_t.append(fpr)
                        tpr_list_t.append(tpr)

                    if validate:
                        dfvalid = pd.read_csv(loadfile2, index_col=0) # load cluster_inferred.csv
                        start_time = perf_counter()

                        alllists = []
                        for i, case in enumerate(pathIDsv):
                            case1 = str(int(case))
                            dfsh = dfvalid.query('case == ' + case1)
                            dfsh = dfsh.query('caprob > ' + str(caprob) + ' & prob > ' + str(prob_threshold))
                            proba = [[] for i in range(len(cluster_index))]
                            proba, total_tiles, tumorcount = shukei(dfsh, proba)
                            anadata = analysis(proba, total_tiles, tumorcount, case)
                            alllists.append(anadata)
                        columnname = set_column()
                        dfva = pd.DataFrame(alllists)
                        dfva = dfva.set_axis(columnname, axis=1)
                        dfva = dfva.set_index('case')
                        dfmerge = pd.merge(dfmaster2, dfva, left_on='case', right_index=True)

                        file_name = "" #Specify save file name
                        dfmerge = caseselect(dfmerge, 'valid')
                        rfccolumn = columnname
                        del rfccolumn[:3]
                        dfmerge.to_csv(root_dir2 + 'validate.csv')
                        dfmasterdata = dfmerge[mastercolumn]
                        dfv = dfmerge
                        validcases = dfv.index.tolist()
                        dfv = dfv.reset_index()
                        valid_df_X = dfv[rfccolumn]
                        valid_X = valid_df_X.values
                        valid_y = dfv[event].to_list()
                        max_list = []
                        ave_list = []
                        top5list = []
                        start_time = perf_counter()
                        for i in range(len(valid_X)):
                            max_prob, ave_prob, top5 = rfc(X, y, top_20, valid_X[i], i, rfc_est, depth, top5list,
                                                           rfccolumn)  # RFC for test
                            max_list.append(max_prob)
                            ave_list.append(ave_prob)
                            if not i == 0 and i % progress == 0:
                                progress_bar(i, len(valid_X), progress, start_time, "RFC (validation data)")
                        valid_df_summary = dfmerge.assign(case=validcases, truth=valid_y,
                                                           max=max_list, ave=ave_list)
                        twodplot(valid_df_summary, savename, 'valid')
                        sort_valid_df_summary = valid_df_summary.sort_values("max")
                        sort_valid_df_summary.to_csv(savename + "valid_summary_" + file_name + ".csv")

                        if decisiontree:
                            top5_valid_df_X = valid_df_X[top5[0]]
                            treeimage(top5_valid_df_X, top5[0], valid_y, depth, file_name)

                        if judge_by_max:
                            judge_list = max_list
                        else:
                            judge_list = ave_list
                        auc_valid, fpr, tpr = roc_plot(valid_y, judge_list, "validation")
                        auc_list_v.append(auc_valid)
                        fpr_list_v.append(fpr)
                        tpr_list_v.append(tpr)

        if AUCsum:
            if testa:
                rocsum_plot(auc_list_t, fpr_list_t, tpr_list_t, depth, 'test')
            if validate:
                rocsum_plot(auc_list_v, fpr_list_v, tpr_list_v, depth, 'valid')
else:
    print('RFC passed.')
