"""CLI 경로, 출력, 종료 코드를 외부 서비스 없이 검증한다."""

from __future__ import annotations

import argparse
import asyncio
import signal
from collections.abc import Awaitable, Iterator
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

from lib import cli
from lib.config import PollingConfig, SymphonyConfig, TrackerConfig, WorkspaceConfig
from lib.orchestrator import StateStore, TaskRecord, TaskState
from lib.tracker import Issue


@dataclass
class Sandbox:
    root: Path
    home: Path
    kill: MagicMock

    @property
    def pid_file(self) -> Path:
        return self.root / "state" / "symphony.pid"


@pytest.fixture(autouse=True)
def sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Sandbox]:
    """실제 홈/프로젝트/프로세스에 도달하는 경계를 모든 시험에서 막는다."""
    root = tmp_path / "project"
    root.mkdir()
    (root / "config.yaml").touch()
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(cli, "__file__", str(root / "lib" / "cli.py"))

    with (
        patch.object(Path, "home", return_value=home),
        patch("lib.cli.os.kill", autospec=True) as kill,
        patch("lib.cli.os.getpid", return_value=4242),
        patch("lib.cli.load_config", side_effect=AssertionError("설정 mock 필요")),
        patch("lib.cli.load_workflow", side_effect=AssertionError("워크플로우 mock 필요")),
        patch("lib.cli.WorkspaceManager", side_effect=AssertionError("워크스페이스 mock 필요")),
        patch("lib.cli.AgentRunner", side_effect=AssertionError("에이전트 mock 필요")),
        patch("lib.cli.GitHubTracker", side_effect=AssertionError("트래커 mock 필요")),
        patch("lib.cli.Orchestrator", side_effect=AssertionError("오케스트레이터 mock 필요")),
        patch("subprocess.Popen", side_effect=AssertionError("실제 프로세스 실행 금지")),
        patch("asyncio.create_subprocess_exec", side_effect=AssertionError("프로세스 실행 금지")),
        patch("asyncio.create_subprocess_shell", side_effect=AssertionError("셸 실행 금지")),
        patch("socket.socket.connect", side_effect=AssertionError("네트워크 연결 금지")),
    ):
        yield Sandbox(root=root, home=home, kill=kill)


@dataclass
class Services:
    config: SymphonyConfig
    orch: MagicMock
    tracker: MagicMock
    make: MagicMock


@pytest.fixture
def services() -> Iterator[Services]:
    config = SymphonyConfig(
        tracker=TrackerConfig(repo="owner/repo", trigger_label="ready"),
        polling=PollingConfig(interval_s=3),
    )
    orch = MagicMock()
    orch.is_stopped = False
    orch.store.load_queue.return_value = []
    orch.dispatch_one = AsyncMock()
    tracker = MagicMock()
    tracker.poll_ready_issues = AsyncMock(return_value=[])
    with (
        patch("lib.cli._make_orchestrator", return_value=(orch, tracker)) as make,
        patch("lib.cli.load_config", return_value=config),
    ):
        yield Services(config=config, orch=orch, tracker=tracker, make=make)


@pytest.fixture
def args(sandbox: Sandbox) -> argparse.Namespace:
    return argparse.Namespace(
        config=sandbox.root / "config.yaml",
        workflow=sandbox.root / "templates" / "WORKFLOW.md",
        issue_number=42,
        foreground=True,
    )


@pytest.mark.parametrize("source", ["script", "cwd", "ancestor", "home", "fallback"])
def test_find_project_root(source: str, sandbox: Sandbox) -> None:
    current = sandbox.root.parent / "elsewhere" / "nested"
    ancestor = current.parent
    home_config = sandbox.home / ".config" / "symphony-cc"
    expected = {
        "script": sandbox.root,
        "cwd": current,
        "ancestor": ancestor,
        "home": home_config,
        "fallback": sandbox.root,
    }[source]
    # 우선순위도 검사하며, /tmp 및 /의 실제 설정 파일은 조회하지 않는다.
    candidates = {
        "script": {sandbox.root / "config.yaml", current / "config.yaml", home_config},
        "cwd": {current / "config.yaml", ancestor / "config.yaml", home_config},
        "ancestor": {ancestor / "config.yaml", home_config},
        "home": {home_config, home_config / "config.yaml"},
        "fallback": set(),
    }[source]
    with (
        patch.object(Path, "cwd", return_value=current),
        patch.object(Path, "exists", autospec=True, side_effect=lambda path: path in candidates),
    ):
        assert cli._find_project_root() == expected


def test_default_paths(sandbox: Sandbox) -> None:
    assert cli._get_project_root() == sandbox.root
    assert cli._get_default_config() == sandbox.root / "config.yaml"
    assert cli._get_default_workflow() == sandbox.root / "templates" / "WORKFLOW.md"
    assert cli._get_state_dir() == sandbox.root / "state"
    assert cli._get_pid_file() == sandbox.pid_file
    assert cli._get_log_dir() == sandbox.root / "logs"


def test_pid_round_trip_and_idempotent_remove(sandbox: Sandbox) -> None:
    assert not sandbox.pid_file.parent.exists()
    assert cli._read_pid() is None
    cli._remove_pid()
    cli._write_pid()
    assert sandbox.pid_file.read_text(encoding="utf-8") == "4242"
    assert cli._read_pid() == 4242
    cli._write_pid()  # 이미 존재하는 state 디렉토리도 허용한다.
    cli._remove_pid()
    cli._remove_pid()
    assert not sandbox.pid_file.exists()
    sandbox.kill.assert_not_called()


@pytest.mark.parametrize("text, expected", [
    (" 1234\n", 1234), ("", None), ("abc", None), ("12.3", None), ("-42", None),
])
def test_read_pid(text: str, expected: int | None, sandbox: Sandbox) -> None:
    sandbox.pid_file.parent.mkdir()
    sandbox.pid_file.write_text(text, encoding="utf-8")
    assert cli._read_pid() == expected
    sandbox.kill.assert_not_called()


@pytest.mark.parametrize("dead, expected", [(False, 0), (True, 1)])
def test_stop_signal_and_stale_pid(
    dead: bool, expected: int, sandbox: Sandbox, args: argparse.Namespace,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli._write_pid()
    if dead:
        sandbox.kill.side_effect = ProcessLookupError
    assert cli._cmd_stop(args) == expected
    sandbox.kill.assert_called_once_with(4242, signal.SIGTERM)
    assert not sandbox.pid_file.exists()
    output = capsys.readouterr().out
    assert ("프로세스 4242가 이미 종료됨" if dead else "종료 신호 전송: PID 4242") in output


@pytest.mark.parametrize("text", [None, "not-a-pid"])
def test_stop_without_pid(
    text: str | None, sandbox: Sandbox, args: argparse.Namespace,
    capsys: pytest.CaptureFixture[str],
) -> None:
    if text is not None:
        sandbox.pid_file.parent.mkdir()
        sandbox.pid_file.write_text(text, encoding="utf-8")
    assert cli._cmd_stop(args) == 1
    assert "실행 중인 데몬이 없습니다" in capsys.readouterr().out
    sandbox.kill.assert_not_called()


@pytest.mark.parametrize("expanded", [False, True])
def test_status(
    expanded: bool, sandbox: Sandbox, args: argparse.Namespace,
    capsys: pytest.CaptureFixture[str],
) -> None:
    state_dir = sandbox.root / "state"
    if expanded:
        store = StateStore(state_dir)
        store.save_queue([TaskRecord(issue_number=1, issue_title="대기 작업")])
        store.save_active(TaskRecord(
            issue_number=2, issue_title="실행 작업", state=TaskState.RUNNING, attempt=2,
        ))
        (state_dir / "completed" / "issue-3.json").write_text("{}", encoding="utf-8")
        (state_dir / "completed" / "other.json").write_text("{}", encoding="utf-8")
        cli._write_pid()

    assert cli._cmd_status(args) == 0
    output = capsys.readouterr().out
    if expanded:
        assert "대기: 1개 | 활성: 1개 | 완료: 1개" in output
        assert "#1 - 대기 작업" in output
        assert "#2 - 실행 작업 (RUNNING, 시도 2)" in output
        assert "데몬 PID: 4242" in output
    else:
        assert "대기: 0개 | 활성: 0개 | 완료: 0개" in output
        assert "데몬: 미실행" in output
        assert "[대기열]" not in output
        assert "[활성]" not in output


@pytest.mark.parametrize("issue", [None, 42])
@pytest.mark.parametrize("tail, expected", [(1, "셋\n"), (2, "둘\n셋\n"), (50, "하나\n둘\n셋\n")])
def test_logs_tail(
    issue: int | None, tail: int, expected: str, sandbox: Sandbox,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log_dir = sandbox.root / "logs"
    log_file = log_dir / "daemon.log" if issue is None else log_dir / f"issue-{issue}" / "agent.log"
    log_file.parent.mkdir(parents=True)
    log_file.write_text("하나\n둘\n셋\n", encoding="utf-8")
    assert cli._cmd_logs(argparse.Namespace(issue=issue, tail=tail)) == 0
    assert capsys.readouterr().out == expected


@pytest.mark.parametrize("issue", [None, 42])
def test_logs_missing(
    issue: int | None, sandbox: Sandbox, capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli._cmd_logs(argparse.Namespace(issue=issue, tail=50)) == 1
    output = capsys.readouterr().out
    assert "로그 파일 없음:" in output
    assert str(sandbox.root / "logs") in output


def test_logs_empty(sandbox: Sandbox, capsys: pytest.CaptureFixture[str]) -> None:
    log_dir = sandbox.root / "logs"
    log_dir.mkdir()
    (log_dir / "daemon.log").touch()
    assert cli._cmd_logs(argparse.Namespace(issue=None, tail=50)) == 0
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("state, expected", [
    (TaskState.SUCCEEDED, 0), (TaskState.PR_CREATED, 0),
    (TaskState.FAILED, 1), (TaskState.ESCALATED, 1),
])
@pytest.mark.parametrize("found", [False, True])
async def test_dispatch(
    state: TaskState, expected: int, found: bool, services: Services,
    args: argparse.Namespace, capsys: pytest.CaptureFixture[str],
) -> None:
    issue = Issue(number=42, title="실제 제목", body="본문")
    services.tracker.poll_ready_issues.return_value = [
        Issue(number=7, title="다른 이슈", body=""), *([issue] if found else []),
    ]
    services.orch.dispatch_one.return_value = TaskRecord(
        issue_number=42, issue_title=issue.title, state=state, attempt=2, cost_usd=1.25,
    )
    assert await cli._cmd_dispatch(args) == expected
    services.make.assert_called_once_with(args.config, args.workflow)
    services.tracker.poll_ready_issues.assert_awaited_once_with("ready")
    services.orch.dispatch_one.assert_awaited_once_with(
        issue if found else Issue(number=42, title="Issue #42", body=""),
    )
    output = capsys.readouterr().out
    assert "이슈 #42 디스패치 중" in output
    assert f"결과: {state.value} (시도 2, 비용 $1.25)" in output


@pytest.mark.parametrize("state, expected", [
    (TaskState.SUCCEEDED, 0), (TaskState.PR_CREATED, 0),
    (TaskState.FAILED, 1), (TaskState.ESCALATED, 1),
])
async def test_retry(
    state: TaskState, expected: int, sandbox: Sandbox, services: Services,
    args: argparse.Namespace, capsys: pytest.CaptureFixture[str],
) -> None:
    completed = sandbox.root / "state" / "completed" / "issue-42.json"
    completed.parent.mkdir(parents=True)
    completed.write_text('{"state": "FAILED"}', encoding="utf-8")
    services.orch.dispatch_one.return_value = TaskRecord(
        issue_number=42, issue_title="재시도", state=state,
    )
    assert await cli._cmd_retry(args) == expected
    services.make.assert_called_once_with(args.config, args.workflow)
    services.orch.dispatch_one.assert_awaited_once_with(
        Issue(number=42, title="Issue #42 (재시도)", body=""),
    )
    services.tracker.poll_ready_issues.assert_not_awaited()
    assert not completed.exists()
    output = capsys.readouterr().out
    assert "이슈 #42 재시도를 위해 다시 디스패치" in output
    assert f"결과: {state.value}" in output


async def test_retry_missing(
    services: Services, args: argparse.Namespace, capsys: pytest.CaptureFixture[str],
) -> None:
    assert await cli._cmd_retry(args) == 1
    services.make.assert_not_called()
    services.orch.dispatch_one.assert_not_awaited()
    assert "이슈 #42의 완료 기록이 없습니다" in capsys.readouterr().out


@pytest.mark.parametrize("timed_out", [False, True])
async def test_start_poll_and_dispatch(
    timed_out: bool, sandbox: Sandbox, services: Services, args: argparse.Namespace,
    capsys: pytest.CaptureFixture[str],
) -> None:
    issues = [Issue(number=1, title="중복", body=""), Issue(number=2, title="신규", body="")]
    services.tracker.poll_ready_issues.return_value = issues
    services.orch.enqueue.side_effect = [ValueError("이미 큐에 있음"), MagicMock()]
    services.orch.store.load_queue.return_value = [
        TaskRecord(issue_number=number, issue_title="작업") for number in (1, 2, 99)
    ]
    services.orch.dispatch_one.return_value = TaskRecord(issue_number=1, issue_title="완료")

    async def finish_wait(awaitable: Awaitable[None], timeout: float) -> None:
        assert timeout == 3
        await awaitable
        services.orch.is_stopped = True
        if timed_out:
            raise asyncio.TimeoutError

    loop = MagicMock()
    with (
        patch("lib.cli.asyncio.get_event_loop", return_value=loop),
        patch("lib.cli.asyncio.sleep", new_callable=AsyncMock) as sleep,
        patch("lib.cli.asyncio.wait_for", side_effect=finish_wait) as wait,
    ):
        assert await cli._cmd_start(args) == 0
    services.make.assert_called_once_with(args.config, args.workflow)
    services.tracker.poll_ready_issues.assert_awaited_once_with("ready")
    assert services.orch.enqueue.call_args_list == [call(issue) for issue in issues]
    assert services.orch.dispatch_one.await_args_list == [call(issue) for issue in issues]
    loop.add_signal_handler.assert_has_calls([
        call(signal.SIGTERM, services.orch.stop), call(signal.SIGINT, services.orch.stop),
    ])
    sleep.assert_awaited_once_with(3)
    assert wait.await_args.kwargs["timeout"] == 3
    assert not sandbox.pid_file.exists()
    output = capsys.readouterr().out
    assert "Symphony-CC 시작 (PID: 4242, repo: owner/repo)" in output
    assert "폴링 간격: 3초, 동시 실행: 2개" in output
    assert "큐 추가: #2 - 신규" in output
    assert "큐 추가: #1" not in output
    assert "Symphony-CC 종료" in output


@pytest.mark.parametrize("poll_error", [False, True])
async def test_start_idle_or_poll_error(
    poll_error: bool, sandbox: Sandbox, services: Services, args: argparse.Namespace,
    capsys: pytest.CaptureFixture[str],
) -> None:
    if poll_error:
        services.tracker.poll_ready_issues.side_effect = RuntimeError("가짜 폴링 실패")

    async def finish_wait(awaitable: Awaitable[None], timeout: float) -> None:
        assert sandbox.pid_file.read_text(encoding="utf-8") == "4242"
        await awaitable
        services.orch.is_stopped = True

    with (
        patch("lib.cli.asyncio.get_event_loop", return_value=MagicMock()),
        patch("lib.cli.asyncio.sleep", new_callable=AsyncMock),
        patch("lib.cli.asyncio.wait_for", side_effect=finish_wait),
    ):
        assert await cli._cmd_start(args) == 0
    services.orch.dispatch_one.assert_not_awaited()
    assert not sandbox.pid_file.exists()
    assert capsys.readouterr().err == ("폴링 에러: 가짜 폴링 실패\n" if poll_error else "")


async def test_start_cancellation_removes_pid(
    sandbox: Sandbox, services: Services, args: argparse.Namespace,
) -> None:
    services.tracker.poll_ready_issues.side_effect = asyncio.CancelledError
    with patch("lib.cli.asyncio.get_event_loop", return_value=MagicMock()):
        with pytest.raises(asyncio.CancelledError):
            await cli._cmd_start(args)
    assert not sandbox.pid_file.exists()


def test_make_orchestrator(sandbox: Sandbox, args: argparse.Namespace) -> None:
    config = SymphonyConfig(
        tracker=TrackerConfig(repo="owner/repo"),
        workspace=WorkspaceConfig(root="~/workspaces"),
    )
    workflow = MagicMock()
    with (
        patch("lib.cli.load_config", return_value=config) as load_config,
        patch("lib.cli.load_workflow", return_value=workflow) as load_workflow,
        patch("lib.cli.WorkspaceManager") as workspace,
        patch("lib.cli.AgentRunner") as runner,
        patch("lib.cli.GitHubTracker") as tracker,
        patch("lib.cli.Orchestrator") as orch,
    ):
        assert cli._make_orchestrator(args.config, args.workflow) == (orch.return_value, tracker.return_value)
    load_config.assert_called_once_with(args.config)
    load_workflow.assert_called_once_with(args.workflow)
    workspace.assert_called_once_with(workspace_root=sandbox.home / "workspaces", repo_path=sandbox.root)
    runner.assert_called_once_with()
    tracker.assert_called_once_with(repo="owner/repo")
    orch.assert_called_once_with(
        config=config, workflow=workflow, workspace=workspace.return_value,
        runner=runner.return_value, state_dir=sandbox.root / "state",
    )


@pytest.mark.parametrize("explicit", [False, True])
async def test_init(explicit: bool) -> None:
    args = argparse.Namespace(repo="owner/repo", budget=2.5)
    if explicit:
        args.workspace_root = "/tmp/fake-workspaces"
        args.non_interactive = True
    with patch("lib.init.init_project", new_callable=AsyncMock) as init_project:
        assert await cli._cmd_init(args) == 0
    init_project.assert_awaited_once_with(
        repo="owner/repo", budget=2.5,
        workspace_root="/tmp/fake-workspaces" if explicit else None,
        interactive=not explicit,
    )


@pytest.mark.parametrize("error", [ValueError, RuntimeError])
async def test_init_failure(error: type[Exception], capsys: pytest.CaptureFixture[str]) -> None:
    with patch("lib.init.init_project", side_effect=error("가짜 실패")):
        assert await cli._cmd_init(argparse.Namespace(repo=None, budget=None)) == 1
    assert capsys.readouterr().err == "초기화 실패: 가짜 실패\n"


def test_dashboard(sandbox: Sandbox, args: argparse.Namespace) -> None:
    with patch("lib.dashboard.DashboardApp") as app:
        assert cli._cmd_dashboard(args) == 0
    app.assert_called_once_with(state_dir=sandbox.root / "state")
    app.return_value.run.assert_called_once_with()


@pytest.mark.parametrize("argv, attributes", [
    (["start"], {"command": "start", "foreground": False}),
    (["start", "-f"], {"foreground": True}),
    (["start", "--foreground"], {"foreground": True}),
    (["stop"], {"command": "stop"}),
    (["status"], {"command": "status"}),
    (["dashboard"], {"command": "dashboard"}),
    (["dispatch", "42"], {"command": "dispatch", "issue_number": 42}),
    (["retry", "42"], {"command": "retry", "issue_number": 42}),
    (["logs"], {"command": "logs", "issue": None, "tail": 50}),
    (["logs", "--issue", "42", "-n", "3"], {"issue": 42, "tail": 3}),
    (["logs", "--tail", "4"], {"tail": 4}),
    (["init"], {"repo": None, "budget": None, "workspace_root": None, "non_interactive": False}),
    (["init", "--repo", "a/b", "--budget", "2.5", "--workspace-root", "/tmp/ws", "--non-interactive"],
     {"repo": "a/b", "budget": 2.5, "workspace_root": "/tmp/ws", "non_interactive": True}),
])
def test_parser_options(argv: list[str], attributes: dict[str, object]) -> None:
    args = cli._build_parser().parse_args(argv)
    for name, expected in attributes.items():
        assert getattr(args, name) == expected
    assert args.config is None
    assert args.workflow is None


@pytest.mark.parametrize("argv, handler, asynchronous", [
    (["stop"], "_cmd_stop", False),
    (["status"], "_cmd_status", False),
    (["logs"], "_cmd_logs", False),
    (["dashboard"], "_cmd_dashboard", False),
    (["start", "-f"], "_cmd_start", True),
    (["dispatch", "42"], "_cmd_dispatch", True),
    (["retry", "42"], "_cmd_retry", True),
    (["init", "--non-interactive"], "_cmd_init", True),
])
@pytest.mark.parametrize("exit_code", [0, 1])
def test_main_routes_and_exit_codes(
    argv: list[str], handler: str, asynchronous: bool, exit_code: int, sandbox: Sandbox,
) -> None:
    mock = AsyncMock(return_value=exit_code) if asynchronous else MagicMock(return_value=exit_code)
    with patch.object(cli, handler, mock):
        assert cli.main(argv) == exit_code
    if asynchronous:
        mock.assert_awaited_once()
    else:
        mock.assert_called_once()
    args = mock.call_args.args[0]
    assert args.command == argv[0]
    assert args.config == sandbox.root / "config.yaml"
    assert args.workflow == sandbox.root / "templates" / "WORKFLOW.md"
    if argv[0] in ("dispatch", "retry"):
        assert args.issue_number == 42


def test_main_explicit_paths(sandbox: Sandbox) -> None:
    config = sandbox.root / "custom.yaml"
    workflow = sandbox.root / "custom.md"
    with (
        patch("lib.cli._cmd_status", return_value=0) as status,
        patch("lib.cli._get_default_config") as default_config,
        patch("lib.cli._get_default_workflow") as default_workflow,
    ):
        assert cli.main(["--config", str(config), "--workflow", str(workflow), "status"]) == 0
    args = status.call_args.args[0]
    assert args.config == config
    assert args.workflow == workflow
    default_config.assert_not_called()
    default_workflow.assert_not_called()


def test_main_uses_sys_argv() -> None:
    with patch("sys.argv", ["symphonyctl", "status"]), patch("lib.cli._cmd_status", return_value=0) as status:
        assert cli.main() == 0
    status.assert_called_once()


@pytest.mark.parametrize("argv, error", [
    ([], "required"), (["unknown"], "invalid choice"),
    (["dispatch", "abc"], "invalid int value"), (["retry"], "required"),
])
def test_main_parse_errors(
    argv: list[str], error: str, capsys: pytest.CaptureFixture[str],
) -> None:
    with patch("lib.cli._get_default_config") as default_config:
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
    assert exc.value.code == 2
    assert error in capsys.readouterr().err
    default_config.assert_not_called()


def test_main_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    output = capsys.readouterr().out
    assert "symphonyctl" in output
    assert "dispatch" in output
