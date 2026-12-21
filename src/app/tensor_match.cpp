#include "trilibgo/app/main_window.h"

#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTimer>

namespace trilibgo::app {
namespace {

QString project_root() {
    return QDir::cleanPath(QCoreApplication::applicationDirPath() + "/..");
}

QString weights_path() {
    return project_root() + "/artifacts/tensor/gui/r240.pt";
}

QString python_path() {
#ifdef Q_OS_WIN
    return project_root() + "/.conda/trilibgo-rl/python.exe";
#else
    return project_root() + "/.conda/trilibgo-rl/bin/python";
#endif
}

}  // namespace

bool MainWindow::model_installed() const {
    return QFileInfo::exists(weights_path());
}

bool MainWindow::in_match() const {
    return mode_->currentIndex() != 0 && !board_widget_->controller().is_replay_mode();
}

bool MainWindow::model_turn() const {
    const auto& state = board_widget_->controller().state();
    const auto human = mode_->currentIndex() == 1 ? core::Stone::Black : core::Stone::White;
    return in_match() && state.phase() == core::Phase::Playing && state.current_player() != human;
}

void MainWindow::start_game() {
    cancel_reply();
    auto& controller = board_widget_->controller();
    if (mode_->currentIndex() != 0) {
        controller.clear_analysis_model();
        controller.new_game({.side_length = 3, .komi = 11.5, .allow_suicide = false});
        if (!worker_) start_worker();
    } else {
        controller.new_game({.side_length = board_side_spin_->value()});
    }
    board_widget_->update();
    refresh_ui();
}

void MainWindow::undo_turn() {
    auto& controller = board_widget_->controller();
    cancel_reply();
    controller.undo();
    // Undo the opponent's answer as well, unless it was still thinking.
    if (model_turn() && controller.state().move_number() > 0) controller.undo();
    board_widget_->update();
    refresh_ui();
}

void MainWindow::cancel_reply() {
    ++request_id_;
    waiting_ = false;
}

void MainWindow::stop_worker() {
    cancel_reply();
    ready_ = false;
    if (!worker_) return;
    worker_->disconnect(this);
    worker_->kill();
    worker_->deleteLater();
    worker_ = nullptr;
}

MainWindow::~MainWindow() {
    stop_worker();
}

void MainWindow::player_failed(const QString& message) {
    stop_worker();
    player_error_ = message;
    refresh_ui();
}

void MainWindow::start_worker() {
    stop_worker();
    player_error_.clear();
    worker_ = new QProcess(this);
    worker_->setWorkingDirectory(project_root());
    connect(worker_, &QProcess::readyReadStandardOutput, this, &MainWindow::read_response);
    connect(worker_, &QProcess::errorOccurred, this, [this](QProcess::ProcessError) {
        player_failed(worker_->errorString());
    });
    connect(worker_, &QProcess::finished, this, [this]() {
        const auto error = QString::fromUtf8(worker_->readAllStandardError()).trimmed();
        player_failed(error.isEmpty() ? "Engine exited." : error.section('\n', -1));
    });
    worker_->start(python_path(), {"-X", "utf8", "-m", "python.rl.gui_player", weights_path()});
    QTimer::singleShot(60000, worker_, [this]() {
        if (!ready_) player_failed("Engine startup timed out.");
    });
}

void MainWindow::request_reply() {
    if (!ready_ || waiting_ || !model_turn()) return;
    QJsonArray moves;
    const auto& state = board_widget_->controller().state();
    for (const auto& move : state.move_history()) {
        moves.append(move.kind == core::MoveKind::Pass ? state.topology().vertex_count() : move.coord.index);
    }
    waiting_ = true;
    const int id = ++request_id_;
    const QJsonObject request{{"id", id}, {"moves", moves}};
    worker_->write(QJsonDocument(request).toJson(QJsonDocument::Compact) + "\n");
    QTimer::singleShot(30000, worker_, [this, id]() {
        if (waiting_ && id == request_id_) player_failed("Move timed out.");
    });
}

void MainWindow::read_response() {
    while (worker_ && worker_->canReadLine()) {
        const auto response = QJsonDocument::fromJson(worker_->readLine()).object();
        if (response.value("ready").toBool()) {
            ready_ = true;
            refresh_ui();
            continue;
        }
        // Ignore results for a previous position, even if the ply count matches.
        if (!waiting_ || response.value("id").toInt(-1) != request_id_ || !model_turn()) continue;
        waiting_ = false;
        auto& controller = board_widget_->controller();
        const int action = response.value("action").toInt(-1);
        const int pass = controller.state().topology().vertex_count();
        if (action == pass && controller.state().move_number() >= 8) {
            controller.pass_turn();
        } else if (action < 0 || action >= pass || !controller.play(action)) {
            player_failed(response.value("error").toString("Model returned an illegal move."));
            return;
        }
        board_widget_->update();
        refresh_ui();
    }
}

void MainWindow::update_match_controls() {
    auto& controller = board_widget_->controller();
    const auto& state = controller.state();
    const bool match = in_match();
    const bool playing = state.phase() == core::Phase::Playing && !controller.is_replay_mode();
    const bool thinking = model_turn();
    board_widget_->setEnabled(!thinking && (!match || playing));
    board_side_spin_->setVisible(!match);
    load_model_button_->setVisible(!match);
    analysis_overlay_button_->setVisible(!match);
    estimate_label_->setVisible(!match);
    finalize_button_->setVisible(!match);
    retry_button_->setVisible(match && !player_error_.isEmpty());
    pass_button_->setEnabled(playing && !thinking && (!match || state.move_number() >= 8));
    const int first_human_ply = match && mode_->currentIndex() == 2 ? 2 : 1;
    undo_button_->setEnabled(!controller.is_replay_mode() && state.move_number() >= first_human_ply);
    if (!match) return;
    QString status;
    if (!player_error_.isEmpty()) status = "R240 error: " + player_error_;
    else if (!playing) status = "Game over";
    else if (!ready_) status = "Loading R240...";
    else if (thinking) status = "R240 is thinking...";
    else status = "Your turn";
    if (state.consecutive_passes() == 1 && !thinking && playing) status += "  (R240 passed)";
    analysis_label_->setText("R240   /   64 simulations\nSide 3   /   Komi 11.5 to White\n" + status);
    request_reply();
}

}  // namespace trilibgo::app