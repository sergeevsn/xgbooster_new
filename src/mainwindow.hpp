// mainwindow.hpp
#pragma once

#include <QMainWindow>
#include <QVector>
#include <QString>
#include <QProgressBar>
#include <QComboBox>
#include <QPushButton>
#include <QLineEdit>
#include <QTableWidget>
#include <QMap> // Для использования QMap<QString, FeatureStats>

#include "xgbooster.hpp"

// Структура для хранения статистики признаков
struct FeatureStats {
    double min = 0.0;
    double max = 0.0;
    double mean = 0.0;
};

class MainWindow : public QMainWindow {
    Q_OBJECT
public:
    MainWindow(QWidget *parent = nullptr);

private slots:
    void loadCSV();
    void startTraining();
    void saveModel();
    void loadModel();
    void predict();
    void updateProgress(float value);
    void loadSegyFeatures();
    void saveSegyResult();

private:
    // Данные
    QVector<QVector<double>> features_, features_test_;
    QVector<double> targets_, targets_test_;
    QVector<float> stabilizer_, stabilizer_test_;
    QVector<QVector<double>> dataRows_;
    QStringList columnNames_;

    // UI элементы
    QComboBox *taskBox_, *targetBox_, *stabilizerBox_;
    QTableWidget *featureTable_;
    QLineEdit *iterEdit_, *depthEdit_, *etaEdit_, *lambdaEdit_;
    QPushButton *loadButton_, *trainButton_, *saveButton_, *loadModelButton_, *predictButton_;
    QProgressBar *progressBar_;
    QPushButton *loadSegyButton_, *saveSegyButton_;

    // SEG-Y данные
    QStringList featuresUsed_;
    QString segyDir_;
    QVector<QVector<double>> segyResults_;
    int segyNumTraces_ = 0;
    int segyNumSamples_ = 0;

    // Модель
    XGBModel *model_ = nullptr;

    // Новые члены класса для сравнения статистики
    QMap<QString, FeatureStats> featureStats_; // Статистика признаков из таблицы
    QVector<int> featureIndices_;             // Индексы выбранных признаков
};