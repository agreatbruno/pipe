#!/usr/bin/env python3
"""Small UCI regression runner. Requires a previously built Pipe binary."""
from __future__ import annotations
import argparse
import re
import sys
from pathlib import Path
from uci_process import UciProcess




def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", type=Path, help="caminho para o binário Pipe 1")
    args = parser.parse_args()
    engine = args.engine.expanduser().resolve()
    if not engine.is_file():
        parser.error(f"binário não encontrado: {engine}")

    uci = UciProcess([str(engine)])
    try:
        uci.send("uci")
        handshake = uci.until(lambda line: line == "uciok", 5, "uciok")
        require(any(line == "id name Pipe 1" for line in handshake), "id name inesperado")
        require(any(line == "option name Ponder type check default false" for line in handshake),
                "opção Ponder ausente")

        uci.send("isready")
        uci.until(lambda line: line == "readyok", 5, "readyok")
        uci.send("setoption name Hash value 16")
        uci.send("setoption name Threads value 2")
        uci.send("position startpos moves e2e4 e7e5")
        uci.send("d")
        board_lines = uci.until(lambda line: line.startswith("FEN: "), 5, "FEN após e4 e5")
        original_fen = next(line[5:] for line in board_lines if line.startswith("FEN: "))
        # After 1.e4 e5, White is to move: two plies have been played.
        # Standard FEN records e6 as the en-passant target after ...e5,
        # even though no white pawn can capture en passant in this position.
        expected_fen = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2"
        require(original_fen == expected_fen,
                f"FEN inesperado após e2e4 e7e5: {original_fen}")

        uci.send("eval detail")
        evaluation = uci.until(lambda line: line.startswith("eval detail mode=classical"),
                               5, "avaliação clássica detalhada")
        detail_line = next(line for line in evaluation if line.startswith("eval detail mode=classical"))
        require("base_mg=" in detail_line and "pawn_mg=" in detail_line
                and "positional_mg=" in detail_line
                and "king_safety_mg=" in detail_line and "tempo=" in detail_line,
                f"avaliação detalhada incompleta: {detail_line}")

        # Malformed FEN and illegal move sequences must not partially overwrite the board.
        uci.send("position fen 8/8/8/8/8/8/8/8 w - - 0 1")
        diagnostic = uci.until(lambda line: line.startswith("info string position:"), 5, "diagnóstico FEN inválido")
        require(any("FEN inválido" in line for line in diagnostic), "diagnóstico FEN não encontrado")
        uci.send("d")
        after_bad_fen = uci.until(lambda line: line.startswith("FEN: "), 5, "tabuleiro após FEN inválido")
        require(next(line[5:] for line in after_bad_fen if line.startswith("FEN: ")) == original_fen,
                "tabuleiro foi alterado por FEN inválido")

        uci.send("position startpos moves e2e4 e7e5 a1a8")
        diagnostic = uci.until(lambda line: line.startswith("info string position:"), 5, "diagnóstico de lance ilegal")
        require(any("lance inválido" in line or "lance ilegal" in line for line in diagnostic),
                "diagnóstico de lance ilegal não encontrado")
        uci.send("d")
        after_bad_move = uci.until(lambda line: line.startswith("FEN: "), 5, "tabuleiro após lance ilegal")
        require(next(line[5:] for line in after_bad_move if line.startswith("FEN: ")) == original_fen,
                "tabuleiro foi parcialmente alterado por sequência inválida")

        uci.send("position startpos")
        uci.send("go nodes 256")
        nodes_result = uci.until(lambda line: line.startswith("bestmove "), 10, "bestmove após go nodes")
        reported = [int(m.group(1)) for line in nodes_result if (m := re.search(r"\bnodes (\d+)\b", line))]
        require(not reported or max(reported) <= 256, f"go nodes excedeu limite: {reported}")

        uci.send("go infinite")
        # Wait for visible analysis output, then stop it explicitly as required by UCI.
        uci.until(lambda line: line.startswith("info depth "), 10, "info depth em go infinite")
        uci.send("stop")
        stopped = uci.until(lambda line: line.startswith("bestmove "), 10, "bestmove após stop")
        require(any(line.startswith("bestmove ") for line in stopped), "bestmove ausente após stop")

        uci.send("position startpos")
        uci.send("go")
        uci.until(lambda line: line.startswith("info depth "), 10, "info depth em go pelado")
        uci.send("stop")
        bare_stopped = uci.until(lambda line: line.startswith("bestmove "), 10, "bestmove após stop em go pelado")
        require(any(line.startswith("bestmove ") for line in bare_stopped), "go pelado não respondeu a stop")

        uci.send("setoption name Ponder value true")
        uci.send("isready")
        uci.until(lambda line: line == "readyok", 5, "readyok após ativar Ponder")
        uci.send("position startpos moves e2e4 e7e5")
        uci.send("go ponder wtime 30000 btime 30000")
        ponder_info = uci.until(lambda line: line.startswith("info depth "), 10, "info depth em go ponder")
        require(not any(line.startswith("bestmove ") for line in ponder_info),
                "ponder emitiu bestmove junto com a primeira análise")
        try:
            premature = uci.until(lambda line: line.startswith("bestmove "), 0.35,
                                  "ausência de bestmove antes de ponderhit")
        except TimeoutError:
            premature = []
        require(not any(line.startswith("bestmove ") for line in premature),
                "ponder emitiu bestmove antes de ponderhit/stop")
        uci.send("ponderhit")
        ponder_ack = uci.until(lambda line: line.startswith("info string ponderhit accepted"),
                               5, "ponderhit aceito")
        require(any("continuing the existing search" in line for line in ponder_ack),
                "ponderhit não confirmou continuação da busca existente")
        uci.send("stop")
        ponder_stopped = uci.until(lambda line: line.startswith("bestmove "), 10,
                                   "bestmove após ponderhit e stop")
        require(any(line.startswith("bestmove ") for line in ponder_stopped),
                "ponder não respondeu após ponderhit/stop")

        # A busca também precisa responder a stop quando a previsão falha,
        # sem exigir ponderhit.
        uci.send("position startpos")
        uci.send("go ponder wtime 30000 btime 30000")
        uci.until(lambda line: line.startswith("info depth "), 10, "info depth em ponder cancelável")
        uci.send("stop")
        canceled_ponder = uci.until(lambda line: line.startswith("bestmove "), 10,
                                   "bestmove após cancelar ponder")
        require(any(line.startswith("bestmove ") for line in canceled_ponder),
                "ponder cancelado não respondeu a stop")

        uci.send("position startpos")
        uci.send("go movetime 120")
        timed = uci.until(lambda line: line.startswith("bestmove "), 5, "bestmove após movetime")
        require(any(line.startswith("bestmove ") for line in timed), "bestmove ausente em movetime")
        print("UCI smoke: PASSOU (protocolo, posição transacional, nodes, infinite/stop, bare go/stop, ponder/ponderhit/stop/cancel, movetime)")
        return 0
    finally:
        uci.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"UCI smoke: FALHOU: {exc}", file=sys.stderr)
        raise SystemExit(1)
