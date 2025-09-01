QT += widgets
CONFIG += c++17

SOURCES += \
    src/main.cpp \
    src/xgbooster.cpp \
    src/mainwindow.cpp \
    src/sgylib/SegyReader.cpp \
    src/sgylib/SegyWriter.cpp \
    src/sgylib/TraceMap.cpp \
    src/sgylib/SegyUtil.cpp

HEADERS += \
    include/xgboost/c_api.h \
    src/xgbooster.hpp \
    src/mainwindow.hpp \
    include/sgylib/SegyReader.hpp \
    include/sgylib/SegyWriter.hpp \
    include/sgylib/TraceMap.hpp \
    include/sgylib/SegyUtil.hpp \
    include/sgylib/TraceFieldMap.hpp \
    include/sgylib/BinFieldMap.hpp

INCLUDEPATH += include
INCLUDEPATH += include/sgylib
LIBS += -L$$PWD/lib -lxgboost
LIBS += -lsqlite3
QMAKE_CXXFLAGS += -fopenmp
QMAKE_LFLAGS += -fopenmp