"""Modern QSS stylesheet for the Distributed Processing Desktop GUI."""

APP_STYLESHEET = """
QMainWindow {
    background-color: #f1f5f9;
}
QWidget {
    color: #0f172a;
    font-family: "Segoe UI", "Inter", -apple-system, sans-serif;
    font-size: 10pt;
}
QLabel, QCheckBox {
    background-color: transparent;
}

/* Left Navigation Sidebar */
QFrame#Sidebar {
    background-color: #0f172a;
    border-right: 1px solid #1e293b;
}
QLabel#SidebarTitle {
    color: #ffffff;
    font-size: 13.5pt;
    font-weight: 800;
    padding: 2px 0;
}
QLabel#SidebarSubtitle {
    color: #94a3b8;
    font-size: 8.5pt;
    margin-bottom: 14px;
}
QPushButton#NavBtn {
    background-color: transparent;
    color: #cbd5e1;
    border: none;
    border-radius: 8px;
    padding: 11px 14px;
    text-align: left;
    font-size: 10pt;
    font-weight: 600;
}
QPushButton#NavBtn:hover {
    background-color: #1e293b;
    color: #ffffff;
}
QPushButton#NavBtn:checked {
    background-color: #2563eb;
    color: #ffffff;
}

/* Cards */
QFrame#Card {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
}
QFrame#Card QWidget {
    background-color: transparent;
}
QLabel#SectionTitle {
    font-size: 15.5pt;
    font-weight: 800;
    color: #0f172a;
}
QLabel#SectionSub {
    font-size: 9.5pt;
    color: #64748b;
}
QLabel#CardTitle {
    font-size: 11pt;
    font-weight: 700;
    color: #1e3a5f;
}
QLabel#KpiValue {
    font-size: 16pt;
    font-weight: 800;
    color: #0f172a;
}
QLabel#KpiLabel {
    font-size: 8.5pt;
    font-weight: 600;
    color: #64748b;
    text-transform: uppercase;
}

/* Inputs */
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 6px 10px;
    min-height: 22px;
    color: #0f172a;
}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {
    border: 1.5px solid #2563eb;
}
QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled {
    background-color: #f1f5f9;
    color: #94a3b8;
    border-color: #e2e8f0;
}
QComboBox QAbstractItemView {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    selection-background-color: #2563eb;
    selection-color: #ffffff;
    outline: 0;
}
QComboBox QAbstractItemView::item {
    background-color: #ffffff;
    color: #0f172a;
    padding: 6px 10px;
}
QComboBox QAbstractItemView::item:selected,
QComboBox QAbstractItemView::item:hover {
    background-color: #2563eb;
    color: #ffffff;
}
/* Stepper + / - Buttons */
QPushButton#StepBtn {
    background-color: #f1f5f9;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    min-width: 30px;
    max-width: 30px;
    min-height: 30px;
    max-height: 30px;
    font-size: 12pt;
    font-weight: 700;
    padding: 0px;
}
QPushButton#StepBtn:hover {
    background-color: #e2e8f0;
    border-color: #94a3b8;
}
QPushButton#StepBtn:pressed {
    background-color: #cbd5e1;
}
QPushButton#StepBtn:disabled {
    background-color: #f8fafc;
    color: #cbd5e1;
    border-color: #e2e8f0;
}

/* Clean CheckBox Indicator */
QCheckBox {
    spacing: 8px;
    font-weight: 600;
    color: #1e293b;
}
QCheckBox:disabled {
    color: #94a3b8;
}
QCheckBox::indicator {
    width: 17px;
    height: 17px;
    border: 1.5px solid #64748b;
    border-radius: 4px;
    background-color: #ffffff;
}
QCheckBox::indicator:hover {
    border-color: #2563eb;
}
QCheckBox::indicator:checked {
    background-color: #2563eb;
    border-color: #2563eb;
}
QCheckBox::indicator:disabled {
    background-color: #f1f5f9;
    border-color: #cbd5e1;
}

/* Buttons */
QPushButton#PrimaryBtn {
    background-color: #2563eb;
    color: #ffffff;
    border: none;
    border-radius: 8px;
    padding: 10px 22px;
    font-weight: 700;
    font-size: 10pt;
}
QPushButton#PrimaryBtn:hover {
    background-color: #1d4ed8;
}
QPushButton#PrimaryBtn:disabled {
    background-color: #cbd5e1;
    color: #64748b;
}
QPushButton#DangerBtn {
    background-color: #dc2626;
    color: #ffffff;
    border: none;
    border-radius: 8px;
    padding: 10px 22px;
    font-weight: 700;
    font-size: 10pt;
}
QPushButton#DangerBtn:hover {
    background-color: #b91c1c;
}
QPushButton#DangerBtn:disabled {
    background-color: #e2e8f0;
    color: #94a3b8;
}
QPushButton#SecondaryBtn {
    background-color: #f8fafc;
    color: #1e293b;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 7px 14px;
    font-weight: 600;
}
QPushButton#SecondaryBtn:hover {
    background-color: #e2e8f0;
    border-color: #94a3b8;
}

/* Progress Bar */
QProgressBar {
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    background-color: #e2e8f0;
    text-align: center;
    font-weight: 700;
    color: #0f172a;
    min-height: 22px;
}
QProgressBar::chunk {
    background-color: #2563eb;
    border-radius: 7px;
}

/* Console Log */
QPlainTextEdit#LogConsole {
    background-color: #0f172a;
    color: #e2e8f0;
    border: 1px solid #1e293b;
    border-radius: 8px;
    font-family: "Consolas", "Courier New", monospace;
    font-size: 9.5pt;
    padding: 8px;
}

/* Tables & Tabs */
QTableWidget {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    gridline-color: #f1f5f9;
    selection-background-color: #eff6ff;
    selection-color: #1e3a8a;
}
QHeaderView::section {
    background-color: #f1f5f9;
    color: #334155;
    font-weight: 700;
    padding: 7px 10px;
    border: none;
    border-bottom: 1px solid #cbd5e1;
}
QTabWidget::pane {
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    background: #ffffff;
}
QTabBar::tab {
    background: #f1f5f9;
    color: #475569;
    padding: 8px 16px;
    margin-right: 4px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background: #ffffff;
    color: #2563eb;
    border: 1px solid #e2e8f0;
    border-bottom: none;
}
"""