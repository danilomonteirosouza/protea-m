"""Contratos de dados entre os módulos do PROTEA-M.

Alterar somente de forma coordenada entre os módulos preditivo e generativo (interface estável).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

N_NIVEIS = 7
EXPLICAR = "EXPLICAR"
ABSTER = "ABSTER"


@dataclass
class SaidaPreditiva:
    """Saída do módulo preditivo para uma criança."""

    id: str
    nivel_previsto: int  # 1..7
    p_calibrada: list[float]  # 7 probabilidades calibradas
    f_binaria: float  # p5 + p6 + p7
    pred_binaria: int  # 1 = simbólico (f_binaria >= 0,5)
    decisao_cefc: str  # EXPLICAR | ABSTER
    explicador: str
    top3: list[dict[str, Any]] = field(default_factory=list)
    versao_modelo: str = ""

    def __post_init__(self) -> None:
        if not 1 <= int(self.nivel_previsto) <= N_NIVEIS:
            raise ValueError(f"nivel_previsto fora de 1..{N_NIVEIS}: {self.nivel_previsto}")
        if len(self.p_calibrada) != N_NIVEIS:
            raise ValueError("p_calibrada deve ter 7 valores")
        if abs(sum(self.p_calibrada) - 1.0) > 1e-6:
            raise ValueError("p_calibrada deve somar 1")
        if self.decisao_cefc not in (EXPLICAR, ABSTER):
            raise ValueError(f"decisao_cefc inválida: {self.decisao_cefc}")

    def nivel_efetivo(self) -> int:
        """Nível usado pelo generativo (rebaixado quando o CEFC retém a explicação)."""
        if self.decisao_cefc == EXPLICAR:
            return int(self.nivel_previsto)
        return max(1, int(self.nivel_previsto) - 1)

    def para_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def de_dict(cls, d: dict[str, Any]) -> "SaidaPreditiva":
        return cls(**d)
