PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS slides (
 id TEXT PRIMARY KEY, title TEXT NOT NULL, inventory TEXT NOT NULL UNIQUE,
 material TEXT NOT NULL, description TEXT NOT NULL, thickness REAL,
 created TEXT NOT NULL, updated TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS scans (
 id TEXT PRIMARY KEY, slide TEXT NOT NULL REFERENCES slides(id), title TEXT NOT NULL,
 lighting TEXT NOT NULL, angle REAL NOT NULL, field TEXT NOT NULL, objective REAL NOT NULL,
 meta TEXT NOT NULL, preserved TEXT NOT NULL, raster TEXT NOT NULL, thumbnail TEXT NOT NULL,
 note TEXT NOT NULL, created TEXT NOT NULL, updated TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS scan_slide ON scans(slide,field,created);
CREATE TABLE IF NOT EXISTS settings (
 scan TEXT NOT NULL REFERENCES scans(id), kind TEXT NOT NULL, data TEXT NOT NULL,
 created TEXT NOT NULL, updated TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 1,
 PRIMARY KEY(scan,kind)
);
CREATE TABLE IF NOT EXISTS marks (
 id TEXT PRIMARY KEY, scan TEXT NOT NULL REFERENCES scans(id), material TEXT NOT NULL,
 geometry TEXT NOT NULL, label TEXT NOT NULL, remark TEXT NOT NULL, enabled INTEGER NOT NULL DEFAULT 1,
 created TEXT NOT NULL, updated TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS mark_scan ON marks(scan,created);
CREATE TABLE IF NOT EXISTS results (
 id TEXT PRIMARY KEY, slide TEXT NOT NULL REFERENCES slides(id),
 scan TEXT NOT NULL REFERENCES scans(id), operation TEXT NOT NULL, title TEXT NOT NULL,
 settings TEXT NOT NULL, payload TEXT NOT NULL, sources TEXT NOT NULL, assets TEXT NOT NULL,
 created TEXT NOT NULL, updated TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS result_scan ON results(scan,operation,created);
CREATE INDEX IF NOT EXISTS result_slide ON results(slide,created);
CREATE TABLE IF NOT EXISTS reviews (
 id TEXT PRIMARY KEY, result TEXT NOT NULL REFERENCES results(id), decision TEXT NOT NULL,
 assessor TEXT NOT NULL, reason TEXT NOT NULL, result_revision INTEGER NOT NULL, created TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS review_result ON reviews(result,created);
CREATE TABLE IF NOT EXISTS sample_points (
 id TEXT PRIMARY KEY, result TEXT NOT NULL REFERENCES results(id), ordinal INTEGER NOT NULL,
 visible INTEGER NOT NULL, decision TEXT NOT NULL, x REAL NOT NULL, y REAL NOT NULL,
 material TEXT NOT NULL, note TEXT NOT NULL, updated TEXT, revision INTEGER NOT NULL DEFAULT 1,
 UNIQUE(result,ordinal)
);
CREATE TABLE IF NOT EXISTS notes (
 id TEXT PRIMARY KEY, result TEXT NOT NULL REFERENCES results(id),
 recorded INTEGER NOT NULL DEFAULT 0, label TEXT NOT NULL, body TEXT NOT NULL, created TEXT NOT NULL,
 revision INTEGER NOT NULL DEFAULT 1
);
