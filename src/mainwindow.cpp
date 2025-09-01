#include "mainwindow.hpp"
#include <QFileDialog>
#include <QMessageBox>
#include <QTextStream>
#include <QHeaderView>
#include <random>
#include <algorithm>
#include <QVBoxLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QCoreApplication>
#include <QDebug>
#include "sgylib/SegyReader.hpp"
#include "sgylib/SegyWriter.hpp"


MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent), featureStats_() {
    setWindowTitle("XGBoost Qt Trainer");
    // --- UI Setup ---
    auto central = new QWidget(this);
    setCentralWidget(central);
    auto layout = new QVBoxLayout(central);
    // Load CSV button
    loadButton_ = new QPushButton("Load CSV", this);
    layout->addWidget(loadButton_);
    connect(loadButton_, &QPushButton::clicked, this, &MainWindow::loadCSV);
    // Feature selector table
    featureTable_ = new QTableWidget(this);
    featureTable_->setColumnCount(1);
    featureTable_->setHorizontalHeaderLabels({"Select Features (check)"});
    featureTable_->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    layout->addWidget(featureTable_);
    // Target & Stabilizer selectors
    QHBoxLayout *rowSelectors = new QHBoxLayout;
    targetBox_ = new QComboBox(this);
    stabilizerBox_ = new QComboBox(this);
    taskBox_ = new QComboBox(this);
    taskBox_->addItems({"Regression", "Classification"});
    rowSelectors->addWidget(new QLabel("Target:"));
    rowSelectors->addWidget(targetBox_);
    rowSelectors->addWidget(new QLabel("Stabilizer:"));
    rowSelectors->addWidget(stabilizerBox_);
    rowSelectors->addWidget(new QLabel("Task:"));
    rowSelectors->addWidget(taskBox_);
    layout->addLayout(rowSelectors);
    // Params inputs
    QHBoxLayout *paramsLayout = new QHBoxLayout;
    iterEdit_ = new QLineEdit("10", this);
    depthEdit_ = new QLineEdit("3", this);
    etaEdit_ = new QLineEdit("0.1", this);
    lambdaEdit_ = new QLineEdit("1", this);
    paramsLayout->addWidget(new QLabel("n_iter:"));
    paramsLayout->addWidget(iterEdit_);
    paramsLayout->addWidget(new QLabel("max_depth:"));
    paramsLayout->addWidget(depthEdit_);
    paramsLayout->addWidget(new QLabel("eta:"));
    paramsLayout->addWidget(etaEdit_);
    paramsLayout->addWidget(new QLabel("lambda:"));
    paramsLayout->addWidget(lambdaEdit_);
    layout->addLayout(paramsLayout);
    // Train button & progress bar
    trainButton_ = new QPushButton("Train Model", this);
    layout->addWidget(trainButton_);
    progressBar_ = new QProgressBar(this);
    progressBar_->setRange(0, 100);
    layout->addWidget(progressBar_);
    // Save / Load model buttons
    QHBoxLayout *modelButtons = new QHBoxLayout;
    saveButton_ = new QPushButton("Save Model", this);
    loadModelButton_ = new QPushButton("Load Model", this);
    modelButtons->addWidget(saveButton_);
    modelButtons->addWidget(loadModelButton_);
    layout->addLayout(modelButtons);
    // Predict button
    predictButton_ = new QPushButton("Predict & Save Results", this);
    layout->addWidget(predictButton_);
    // SEG-Y buttons
    QHBoxLayout *segyButtons = new QHBoxLayout;
    loadSegyButton_ = new QPushButton("Загрузить SEG-Y признаки", this);
    saveSegyButton_ = new QPushButton("Сохранить SEG-Y результат", this);
    segyButtons->addWidget(loadSegyButton_);
    segyButtons->addWidget(saveSegyButton_);
    layout->addLayout(segyButtons);
    connect(loadSegyButton_, &QPushButton::clicked, this, &MainWindow::loadSegyFeatures);
    connect(saveSegyButton_, &QPushButton::clicked, this, &MainWindow::saveSegyResult);
    // Connections
    connect(trainButton_, &QPushButton::clicked, this, &MainWindow::startTraining);
    connect(saveButton_, &QPushButton::clicked, this, &MainWindow::saveModel);
    connect(loadModelButton_, &QPushButton::clicked, this, &MainWindow::loadModel);
    connect(predictButton_, &QPushButton::clicked, this, &MainWindow::predict);
    // Initially disable buttons except load CSV
    trainButton_->setEnabled(false);
    saveButton_->setEnabled(false);
    loadModelButton_->setEnabled(false);
    predictButton_->setEnabled(false);
    loadSegyButton_->setEnabled(false);
    saveSegyButton_->setEnabled(false);
}

// --- Slots Implementation ---
void MainWindow::loadCSV() {
    QString filename = QFileDialog::getOpenFileName(this, "Open CSV File", "", "CSV files (*.csv);;All files (*)");
    if (filename.isEmpty())
        return;
    QFile file(filename);
    if (!file.open(QIODevice::ReadOnly)) {
        QMessageBox::warning(this, "Error", "Cannot open file");
        return;
    }
    QTextStream in(&file);
    // Read header
    if (in.atEnd()) {
        QMessageBox::warning(this, "Error", "Empty file");
        return;
    }
    QString headerLine = in.readLine();
    columnNames_ = headerLine.split(',');
    // Setup UI for column selectors
    targetBox_->clear();
    stabilizerBox_->clear();
    targetBox_->addItems(columnNames_);
    stabilizerBox_->addItem("None");
    stabilizerBox_->addItems(columnNames_);
    featureTable_->setRowCount(columnNames_.size());
    for (int i = 0; i < columnNames_.size(); ++i) {
        auto item = new QTableWidgetItem(columnNames_[i]);
        item->setCheckState(Qt::Unchecked);
        featureTable_->setItem(i, 0, item);
    }
    // Read all data rows
    QVector<QVector<double>> dataRows;
    while (!in.atEnd()) {
        QString line = in.readLine();
        if (line.trimmed().isEmpty()) continue;
        auto parts = line.split(',');
        if (parts.size() != columnNames_.size()) {
            QMessageBox::warning(this, "Error", "Inconsistent number of columns");
            return;
        }
        QVector<double> row;
        bool ok;
        for (auto& p : parts) {
            double val = p.toDouble(&ok);
            if (!ok) val = 0.0;
            row.append(val);
        }
        dataRows.append(row);
    }
    file.close();
    // Save full data in targets/features later
    features_.clear();
    targets_.clear();
    stabilizer_.clear();
    features_test_.clear();
    targets_test_.clear();
    stabilizer_test_.clear();
    trainButton_->setEnabled(true);
    QMessageBox::information(this, "CSV Loaded", QString("Loaded %1 rows, %2 columns").arg(dataRows.size()).arg(columnNames_.size()));
    // Save all dataRows in a member variable for splitting later
    // (We add it as a member QVector<QVector<double>> dataRows_)
    // Удаляем строки, где target = -999
    int targetIdx = targetBox_->currentIndex();
    if (targetIdx >= 0) {
        QVector<QVector<double>> filteredRows;
        for (const auto& row : dataRows) {
            if (row[targetIdx] != -999.0)
                filteredRows.append(row);
        }
        qDebug() << "Отфильтровано строк с target = -999:" << (dataRows.size() - filteredRows.size());
        dataRows_ = filteredRows;
    } else {
        dataRows_ = dataRows;
    }
}

// -------- Training --------
void MainWindow::startTraining() {
    // Validate selection
    QVector<int> featureIndices;
    for (int i = 0; i < featureTable_->rowCount(); ++i) {
        auto item = featureTable_->item(i, 0);
        if (item->checkState() == Qt::Checked)
            featureIndices.append(i);
    }
    // Сохраняем имена выбранных признаков для дальнейшей работы с SEG-Y
    featuresUsed_.clear();
    for (int fidx : featureIndices) {
        featuresUsed_ << columnNames_[fidx];
    }
    qDebug() << "featuresUsed_ после обучения:" << featuresUsed_;
    if (featureIndices.isEmpty()) {
        QMessageBox::warning(this, "Error", "Select at least one feature");
        return;
    }
    int targetIdx = targetBox_->currentIndex();
    if (targetIdx < 0) {
        QMessageBox::warning(this, "Error", "Select target column");
        return;
    }
    int stabilizerIdx = stabilizerBox_->currentIndex() - 1; // -1 means None selected
    // Extract data and split 66% train, 34% test
    int totalRows = dataRows_.size();
    if (totalRows < 2) {
        QMessageBox::warning(this, "Error", "Not enough data");
        return;
    }
    // Shuffle indices
    QVector<int> indices(totalRows);
    std::iota(indices.begin(), indices.end(), 0);
    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(indices.begin(), indices.end(), g);
    int trainCount = totalRows * 0.66;
    features_.clear();
    targets_.clear();
    stabilizer_.clear();
    features_test_.clear();
    targets_test_.clear();
    stabilizer_test_.clear();
    for (int i = 0; i < totalRows; ++i) {
        int row = indices[i];
        QVector<double> featRow;
        for (int fidx : featureIndices)
            featRow.append(dataRows_[row][fidx]);
        if (i < trainCount) {
            features_.append(featRow);
            targets_.append(dataRows_[row][targetIdx]);
            if (stabilizerIdx >= 0)
                stabilizer_.append(static_cast<float>(dataRows_[row][stabilizerIdx]));
        } else {
            features_test_.append(featRow);
            targets_test_.append(dataRows_[row][targetIdx]);
            if (stabilizerIdx >= 0)
                stabilizer_test_.append(static_cast<float>(dataRows_[row][stabilizerIdx]));
        }
    }
    // Build params map
    QMap<QString, QString> params;
    params["num_boost_round"] = iterEdit_->text();
    params["max_depth"] = depthEdit_->text();
    params["eta"] = etaEdit_->text();
    params["lambda"] = lambdaEdit_->text();
    // Delete old model
    if (model_) {
        model_->deleteLater();
        model_ = nullptr;
    }
    bool isRegression = (taskBox_->currentText() == "Regression");
    if (isRegression) {
        model_ = new XGBRegressor(params, this);
    } else {
        model_ = new XGBClassifier(params, this);
    }
    // Connect progress signal
    connect(model_, &XGBModel::progress, this, &MainWindow::updateProgress);
    // Train with stabilizer if classification
    if (!isRegression && !stabilizer_.isEmpty()) {
        auto *cls = dynamic_cast<XGBClassifier*>(model_);
        cls->Fit(features_, targets_, stabilizer_, 0.0f, 1.0f);
    } else {
        model_->Fit(features_, targets_, 0.0f, 1.0f);
    }
    saveButton_->setEnabled(true);
    loadModelButton_->setEnabled(true);
    predictButton_->setEnabled(true);
    loadSegyButton_->setEnabled(true);
    saveSegyButton_->setEnabled(true);
    QMessageBox::information(this, "Training", "Training finished.");
}

void MainWindow::updateProgress(float value) {
    int ivalue = static_cast<int>(value * 100);
    progressBar_->setValue(ivalue);
}

// -------- Save/Load Model --------
void MainWindow::saveModel() {
    if (!model_) {
        QMessageBox::warning(this, "Error", "No model to save");
        return;
    }
    QString filename = QFileDialog::getSaveFileName(this, "Save Model", "", "XGB Model (*.model)");
    if (filename.isEmpty())
        return;
    model_->SaveModel(filename);
}

void MainWindow::loadModel() {
    QString filename = QFileDialog::getOpenFileName(this, "Load Model", "", "XGB Model (*.model)");
    if (filename.isEmpty())
        return;
    QMap<QString, QString> dummyParams; // params won't be used here
    bool isRegression = (taskBox_->currentText() == "Regression");
    if (model_) {
        model_->deleteLater();
        model_ = nullptr;
    }
    if (isRegression)
        model_ = new XGBRegressor(dummyParams, this);
    else
        model_ = new XGBClassifier(dummyParams, this);
    model_->LoadModel(filename);
    saveButton_->setEnabled(true);
    loadModelButton_->setEnabled(true);
    predictButton_->setEnabled(true);
    loadSegyButton_->setEnabled(true);
    saveSegyButton_->setEnabled(true);
    QMessageBox::information(this, "Load Model", "Model loaded.");
}

// -------- Predict --------
void MainWindow::predict() {
    if (!model_) {
        QMessageBox::warning(this, "Error", "No model loaded");
        return;
    }
    if (features_test_.isEmpty()) {
        QMessageBox::warning(this, "Error", "No test data available");
        return;
    }
    QVector<double> preds = model_->Predict(features_test_);
    if (preds.size() != targets_test_.size()) {
        QMessageBox::warning(this, "Error", "Prediction size mismatch");
        return;
    }
    QString filename = QFileDialog::getSaveFileName(this, "Save Predictions CSV", "", "CSV files (*.csv)");
    if (filename.isEmpty())
        return;
    QFile file(filename);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Text)) {
        QMessageBox::warning(this, "Error", "Cannot open file for writing");
        return;
    }
    QTextStream out(&file);
    out << "y_true,y_pred\n";
    for (int i = 0; i < preds.size(); ++i) {
        out << QString::number(targets_test_[i]) << "," << QString::number(preds[i]) << "\n";
    }
    file.close();
    QMessageBox::information(this, "Predict", "Predictions saved.");
}

// -------- SEG-Y Processing --------
void MainWindow::loadSegyFeatures() {
    try {
        QString dir = QFileDialog::getExistingDirectory(this, "Выберите папку с SEG-Y признаками");
        qDebug() << "Выбрана папка:" << dir;
        if (dir.isEmpty()) return;
        segyDir_ = dir;
        // Открываем все файлы признаков
        std::vector<std::unique_ptr<SegyReader>> readers;
        std::vector<std::string> tracemap_names;
        qDebug() << "Используемые признаки:" << featuresUsed_;
        for (int i = 0; i < featuresUsed_.size(); ++i) {
            QString feature = featuresUsed_[i];
            QString path = dir + "/" + feature + ".sgy";
            qDebug() << QString("[%1] Признак: '%2' -> файл: '%3'").arg(i).arg(feature).arg(path);
            QFileInfo fi(path);
            if (!fi.exists()) {
                qDebug() << "  ВНИМАНИЕ: файл не найден!";
                QMessageBox::warning(this, "SEG-Y", QString("Файл признака не найден: %1").arg(path));
                return;
            }
        }
        for (const QString& feature : featuresUsed_) {
            QString path = dir + "/" + feature + ".sgy";
            qDebug() << "Пытаемся открыть файл признака:" << path;
            auto reader = std::make_unique<SegyReader>(path.toStdString(), "r");
            // Создаём карту трасс для INLINE_3D
            std::string tracemap_name = "INLINE_3D";
            reader->build_tracemap(tracemap_name, "", std::vector<std::string>{"INLINE_3D"});
            tracemap_names.push_back(tracemap_name);
            readers.emplace_back(std::move(reader));
        }
        qDebug() << "Всего файлов признаков открыто:" << readers.size();
        // Получаем список всех INLINE_3D (по первому файлу)
        auto tracemap_ptr = readers[0]->get_tracemap(tracemap_names[0]);
        if (!tracemap_ptr) {
            qDebug() << "TraceMap для INLINE_3D не найден в первом файле.";
            QMessageBox::warning(this, "SEG-Y", "TraceMap для INLINE_3D не найден в первом файле.");
            return;
        }
        std::vector<int> all_inlines = tracemap_ptr->get_unique_values("INLINE_3D");
        qDebug() << "Найдено INLINE_3D:" << all_inlines.size();
        progressBar_->setRange(0, static_cast<int>(all_inlines.size()));
        // Дообучение модели на всех данных из CSV
        if (model_) {
            qDebug() << "Дообучение модели на всём CSV...";
            model_->Fit(features_, targets_);
        }
        // Буфер для хранения результатов по всем INLINE
        segyResults_.clear();
        segyResults_.resize(all_inlines.size());
        
        // Сбор статистики по признакам из таблицы
        featureStats_.clear();
        for (int fidx : featureIndices_) {
            QString featureName = columnNames_[fidx];
            QVector<double> values;
            for (const auto& row : dataRows_) {
                values.append(row[fidx]);
            }
            if (!values.isEmpty()) {
                FeatureStats stats;
                stats.min = *std::min_element(values.begin(), values.end());
                stats.max = *std::max_element(values.begin(), values.end());
                stats.mean = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
                featureStats_[featureName] = stats;
            }
        }

        for (size_t i = 0; i < all_inlines.size(); ++i) {
            int inline_val = all_inlines[i];
            qDebug() << "Обработка INLINE_3D:" << inline_val;
            std::vector<std::vector<std::vector<float>>> gathers_per_feature;
            int num_traces = -1, num_samples = -1;
            // Считываем gather для каждого признака
            for (size_t f = 0; f < readers.size(); ++f) {
                auto& reader = readers[f];
                auto gather = reader->get_gather(tracemap_names[f], {inline_val});
                if (gather.empty()) {
                    qDebug() << "  Gather пуст для INLINE_3D=" << inline_val << ", признак:" << featuresUsed_[int(f)];
                    QMessageBox::warning(this, "SEG-Y", QString("Gather пуст для INLINE_3D=%1, признак=%2").arg(inline_val).arg(featuresUsed_[int(f)]));
                    return;
                }
                if (num_traces == -1) num_traces = static_cast<int>(gather.size());
                if (num_samples == -1 && !gather.empty()) num_samples = static_cast<int>(gather[0].size());
                gathers_per_feature.push_back(std::move(gather));
            }
            qDebug() << "  Всего traces:" << num_traces << ", samples per trace:" << num_samples;

            // Проверка согласованности трасс и сэмплов
            for (size_t f = 1; f < gathers_per_feature.size(); ++f) {
                if (gathers_per_feature[f].size() != num_traces || 
                    (!gathers_per_feature[f].empty() && gathers_per_feature[f][0].size() != num_samples)) {
                    throw std::invalid_argument("Количество трасс или сэмплов не совпадает между файлами признаков");
                }
            }

            // Формируем X_pred: [n_traces * n_samples][n_features]
            QVector<QVector<double>> X_pred;
            X_pred.reserve(num_traces * num_samples);
            for (int t = 0; t < num_traces; ++t) {
                for (int s = 0; s < num_samples; ++s) {
                    QVector<double> feature_vector;
                    for (size_t f = 0; f < gathers_per_feature.size(); ++f) {
                        feature_vector.append(static_cast<double>(gathers_per_feature[f][t][s]));
                    }
                    X_pred.append(feature_vector);
                }
            }
            qDebug() << "  X_pred.size() =" << X_pred.size() << ", X_pred[0].size() =" << (X_pred.isEmpty() ? 0 : X_pred[0].size());

            // Сравнение статистики между таблицей и SEG-Y
            for (size_t f = 0; f < featuresUsed_.size(); ++f) {
                QString featureName = featuresUsed_[f];
                if (!featureStats_.contains(featureName)) {
                    qDebug() << "Статистика для признака" << featureName << "не найдена!";
                    continue;
                }

                // Статистика из таблицы
                FeatureStats tableStats = featureStats_[featureName];

                // Статистика из SEG-Y
                QVector<double> segyValues;
                for (const auto& trace : gathers_per_feature[f]) {
                    for (float val : trace) {
                        segyValues.append(val);
                    }
                }

                FeatureStats segyStats;
                if (!segyValues.isEmpty()) {
                    segyStats.min = *std::min_element(segyValues.begin(), segyValues.end());
                    segyStats.max = *std::max_element(segyValues.begin(), segyValues.end());
                    segyStats.mean = std::accumulate(segyValues.begin(), segyValues.end(), 0.0) / segyValues.size();
                }

                // Вывод сравнения
                qDebug() << QString("%1: table min=%2, max=%3, mean=%4; segy min=%5, max=%6, mean=%7")
                           .arg(featureName)
                           .arg(tableStats.min).arg(tableStats.max).arg(tableStats.mean)
                           .arg(segyStats.min).arg(segyStats.max).arg(segyStats.mean);

                // Предупреждение о значительных расхождениях
                double diffMean = std::abs(tableStats.mean - segyStats.mean);
                if (diffMean > 10.0) { // Порог 10.0 для примера
                    qDebug() << "Внимание: большое расхождение в средних значениях для признака" << featureName;
                }
            }

            // Предсказание
            QVector<double> y_pred = model_->Predict(X_pred);
            qDebug() << "  y_pred.size() =" << y_pred.size();
            // Сохраняем результат для последующей записи в SEG-Y
            segyResults_[i] = std::move(y_pred);
            progressBar_->setValue(static_cast<int>(i + 1));
            QCoreApplication::processEvents();
        }
        QMessageBox::information(this, "SEG-Y", "Обработка SEG-Y завершена. Для сохранения результата используйте соответствующую кнопку.");
    } catch (const std::exception& ex) {
        qDebug() << "Исключение при обработке SEG-Y:" << ex.what();
        QMessageBox::critical(this, "SEG-Y", QString("Ошибка: %1").arg(ex.what()));
    } catch (...) {
        qDebug() << "Неизвестное исключение при обработке SEG-Y.";
        QMessageBox::critical(this, "SEG-Y", "Неизвестная ошибка при обработке SEG-Y.");
    }
}

void MainWindow::saveSegyResult() {
    if (segyResults_.isEmpty()) {
        QMessageBox::warning(this, "SEG-Y", "Нет результатов для сохранения. Сначала выполните обработку SEG-Y.");
        return;
    }
    QString outPath = QFileDialog::getSaveFileName(this, "Сохранить SEG-Y результат", "", "SEG-Y files (*.sgy)");
    if (outPath.isEmpty()) return;
    // Открываем первый файл признака для копирования заголовков
    if (featuresUsed_.isEmpty()) {
        QMessageBox::warning(this, "SEG-Y", "Список признаков пуст.");
        return;
    }
    if (segyDir_.isEmpty()) {
        QMessageBox::warning(this, "SEG-Y", "Папка с SEG-Y признаками не выбрана. Сначала выполните обработку SEG-Y.");
        return;
    }
    QString firstSegyPath = segyDir_ + "/" + featuresUsed_.first() + ".sgy";
    SegyReader reader(firstSegyPath.toStdString(), "r");
    reader.build_tracemap("INLINE_3D", "", std::vector<std::string>{"INLINE_3D"});
    // Создаём writer на основе reader
    SegyWriter writer(outPath.toStdString(), reader);
    // Получаем список всех INLINE_3D
    auto tracemap_ptr = reader.get_tracemap("INLINE_3D");
    if (!tracemap_ptr) {
        QMessageBox::warning(this, "SEG-Y", "TraceMap для INLINE_3D не найден в исходном файле.");
        return;
    }
    std::vector<int> all_inlines = tracemap_ptr->get_unique_values("INLINE_3D");
    // Для каждого INLINE записываем предсказания
    int result_idx = 0;
    for (int inline_val : all_inlines) {
        auto headers = reader.get_gather_headers("INLINE_3D", {inline_val});
        const QVector<double>& y_pred = segyResults_[result_idx];
        int num_traces = headers.size();
        int num_samples = y_pred.size() / num_traces;
        if (num_traces * num_samples != y_pred.size()) {
            qDebug() << "Ошибка: размер y_pred не кратен числу трасс!";
            QMessageBox::warning(this, "SEG-Y", "Ошибка: размер y_pred не кратен числу трасс!");
            return;
        }
        std::vector<std::vector<float>> traces;
        for (int t = 0; t < num_traces; ++t) {
            std::vector<float> trace;
            for (int s = 0; s < num_samples; ++s) {
                int idx = t * num_samples + s;
                trace.push_back(static_cast<float>(y_pred[idx]));
            }
            traces.push_back(trace);
        }
        qDebug() << "INLINE" << inline_val << ": записываем" << traces.size() << "traces по" << (traces.empty() ? 0 : traces[0].size()) << "samples";
        writer.write_gather(headers, traces);
        ++result_idx;
    }
    QMessageBox::information(this, "SEG-Y", "Результат успешно сохранён в SEG-Y файл.");
}