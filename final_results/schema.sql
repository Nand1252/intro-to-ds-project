CREATE TABLE experiments(experiment_id TEXT PRIMARY KEY, feature_set TEXT, model TEXT,
        parameters TEXT, threshold REAL, cv_ap REAL, ap REAL, precision REAL, recall REAL, f1 REAL,
        accuracy REAL, brier REAL, tn INTEGER, fp INTEGER, fn INTEGER, tp INTEGER);

CREATE TABLE predictions(experiment_id TEXT REFERENCES experiments(experiment_id),
        session_id INTEGER REFERENCES sessions(session_id), probability REAL, predicted_class INTEGER,
        PRIMARY KEY(experiment_id,session_id));

CREATE TABLE sessions ("session_id" INTEGER PRIMARY KEY,"Administrative" INTEGER,"Administrative_Duration" REAL,"Informational" INTEGER,"Informational_Duration" REAL,"ProductRelated" INTEGER,"ProductRelated_Duration" REAL,"BounceRates" REAL,"ExitRates" REAL,"PageValues" REAL,"SpecialDay" REAL,"Month" TEXT,"OperatingSystems" INTEGER,"Browser" INTEGER,"Region" INTEGER,"TrafficType" INTEGER,"VisitorType" TEXT,"Weekend" INTEGER,"Revenue" INTEGER,"month_number" INTEGER,"ProductSecondsPerPage" REAL,"feature_group" TEXT,"exact_duplicate" INTEGER);

CREATE TABLE splits(protocol TEXT, session_id INTEGER REFERENCES sessions(session_id), role TEXT,
        PRIMARY KEY(protocol,session_id));

CREATE INDEX sessions_month ON sessions(month_number);

CREATE INDEX splits_role ON splits(protocol,role);