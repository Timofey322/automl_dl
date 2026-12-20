"""Write the latest selective backtest canvas with embedded session paths."""

from __future__ import annotations

import json
from pathlib import Path

SRC = Path(__file__).resolve().parent / "runs" / "backtest_trades_fixed.json"
DST = Path(r"C:\Users\User\.cursor\projects\d-year-project\canvases\backtest-trades.canvas.tsx")

TEMPLATE = r'''import {
  Button,
  H1,
  H2,
  LineChart,
  Row,
  Select,
  Stack,
  Stat,
  Text,
  Toggle,
  useCanvasState,
  useHostTheme,
  useMemo,
} from "cursor/canvas";

type Bar = [number, number, number, number];
type Trade = {
  issued: boolean;
  confidence: number;
  side: number;
  bars: Bar[];
  entry?: number;
  take?: number;
  stop?: number;
  exit?: number;
  reason?: "take" | "stop" | "session";
  net?: number;
  exit_i?: number;
};
type Payload = {
  sessions: string[];
  assets: string[];
  trades: Record<string, Trade[]>;
  summary: {
    opportunities: number;
    issued: number;
    skipped: number;
    take: number;
    stop: number;
    session: number;
    mean_net_bp: number;
    sum_net_bp: number;
    threshold: number;
  };
  first_issued: Record<string, number>;
};

const DATA: Payload = __DATA__;

const REASON: Record<NonNullable<Trade["reason"]>, string> = {
  take: "тейк",
  stop: "стоп",
  session: "выход в конце сессии",
};

export default function BacktestTrades() {
  const [asset, setAsset] = useCanvasState("asset", "SPX");
  const [session, setSession] = useCanvasState("session", DATA.first_issued.SPX ?? 0);
  const [onlyIssued, setOnlyIssued] = useCanvasState("onlyIssued", true);
  const trades = DATA.trades[asset] ?? DATA.trades.SPX;
  const index = Math.min(Math.max(session, 0), trades.length - 1);
  const trade = trades[index];
  const date = DATA.sessions[index];
  const equity = useMemo(() => {
    let sum = 0;
    return trades.map((item) => {
      if (item.issued && item.net !== undefined) sum += item.net;
      return Math.round(sum * 10) / 10;
    });
  }, [trades]);
  const monthLabels = DATA.sessions.map((day, i) =>
    i === 0 || day.slice(0, 7) !== DATA.sessions[i - 1].slice(0, 7) ? day.slice(0, 7) : "",
  );

  const step = (direction: number) => {
    let next = index + direction;
    while (next >= 0 && next < trades.length) {
      if (!onlyIssued || trades[next].issued) {
        setSession(next);
        return;
      }
      next += direction;
    }
  };

  return (
    <Stack gap={20}>
      <Stack gap={6}>
        <H1>Сделки с фиксированным порогом</H1>
        <Text tone="secondary">
          Тест {DATA.sessions[0]} — {DATA.sessions[DATA.sessions.length - 1]}. Прогноз выдаётся,
          только если уверенность не ниже {DATA.summary.threshold.toFixed(3)}. Порог выбран на
          обучении и на тесте не менялся. Вход на открытии сессии, тейк и стоп на расстоянии
          предсказанной силы. Цена — mid Dukascopy.
        </Text>
      </Stack>

      <Row gap={20} wrap>
        <Stat value={String(DATA.summary.issued)} label="Выдано прогнозов" />
        <Stat value={String(DATA.summary.skipped)} label="Пропущено" />
        <Stat value={`${DATA.summary.mean_net_bp} bp`} label="Средний net выданных" />
        <Stat value={`${DATA.summary.sum_net_bp} bp`} label="Сумма net выданных" />
        <Stat value={String(DATA.summary.take)} label="Тейк" tone="success" />
        <Stat value={String(DATA.summary.stop)} label="Стоп" tone="danger" />
        <Stat value={String(DATA.summary.session)} label="Выход в конце сессии" />
      </Row>

      <Row gap={12} align="center" wrap>
        <Select
          value={asset}
          onChange={(value) => {
            setAsset(value);
            setSession(DATA.first_issued[value] ?? 0);
          }}
          options={DATA.assets.map((name) => ({ value: name, label: name }))}
        />
        <Select
          value={String(index)}
          onChange={(value) => setSession(Number(value))}
          options={DATA.sessions.map((day, i) => ({
            value: String(i),
            label: trades[i]?.issued ? `${day} · сделка` : day,
          }))}
        />
        <Button variant="secondary" disabled={index === 0} onClick={() => step(-1)}>
          Предыдущая
        </Button>
        <Button variant="secondary" disabled={index === trades.length - 1} onClick={() => step(1)}>
          Следующая
        </Button>
        <Toggle checked={onlyIssued} onChange={setOnlyIssued} />
        <Text tone="secondary">Листать только выданные прогнозы</Text>
      </Row>

      <Stack gap={8}>
        <H2>
          {trade.issued
            ? `${asset}, ${date}: ${trade.side > 0 ? "лонг" : "шорт"}, ${REASON[trade.reason ?? "session"]}, ${trade.net} bp`
            : `${asset}, ${date}: прогноз не выдан, уверенность ${trade.confidence.toFixed(3)}`}
        </H2>
        <SessionChart trade={trade} />
        <Text tone="secondary" size="small">
          Ось X — ход сессии от открытия до закрытия. Ось Y — цена mid. Свеча собрана из минутных
          баров, 48 интервалов. На выданной сделке горизонтали: вход, тейк, стоп. Точка — выход.
        </Text>
      </Stack>

      <Stack gap={8}>
        <H2>Накопленный net выданных сделок, {asset}</H2>
        <LineChart
          categories={monthLabels}
          series={[{ name: "Накопленный net, bp", data: equity, tone: "neutral" }]}
          height={220}
          beginAtZero={false}
          valueSuffix=" bp"
        />
        <Text tone="secondary" size="small">
          Одна точка — одна сессия теста. Пропущенный прогноз net не меняет. Подписи оси — месяц.
          Источник: бэктест с фиксированным порогом 0.041, {DATA.sessions[0]} —{" "}
          {DATA.sessions[DATA.sessions.length - 1]}.
        </Text>
      </Stack>
    </Stack>
  );
}

function SessionChart({ trade }: { trade: Trade }) {
  const theme = useHostTheme();
  const width = 920;
  const height = 380;
  const left = 64;
  const right = 16;
  const top = 16;
  const bottom = 36;
  const lows = trade.bars.map((bar) => bar[2]);
  const highs = trade.bars.map((bar) => bar[1]);
  const marks = trade.issued
    ? [trade.stop ?? 0, trade.take ?? 0, trade.entry ?? 0, trade.exit ?? 0]
    : [];
  const yMin = Math.min(...lows, ...marks);
  const yMax = Math.max(...highs, ...marks);
  const pad = (yMax - yMin) * 0.06 || 1;
  const lo = yMin - pad;
  const hi = yMax + pad;
  const plotW = width - left - right;
  const plotH = height - top - bottom;
  const x = (i: number) => left + ((i + 0.5) / trade.bars.length) * plotW;
  const y = (price: number) => top + ((hi - price) / (hi - lo)) * plotH;
  const candleW = Math.max(3, (plotW / trade.bars.length) * 0.62);
  const up = theme.palette.diffStripAdded;
  const down = theme.palette.diffStripRemoved;
  const ticks = 4;
  const yTicks = Array.from({ length: ticks + 1 }, (_, i) => lo + ((hi - lo) * i) / ticks);

  return (
    <svg viewBox={`0 0 ${width} ${height}`} width="100%" role="img" aria-label="Цена сессии и уровни сделки">
      {yTicks.map((tick) => (
        <g key={tick}>
          <line x1={left} x2={width - right} y1={y(tick)} y2={y(tick)} stroke={theme.stroke.tertiary} />
          <text x={left - 8} y={y(tick) + 4} textAnchor="end" fill={theme.text.tertiary} fontSize={11}>
            {tick.toFixed(0)}
          </text>
        </g>
      ))}
      {trade.bars.map((bar, i) => {
        const rising = bar[3] >= bar[0];
        const color = rising ? up : down;
        const bodyTop = y(Math.max(bar[0], bar[3]));
        const bodyBot = y(Math.min(bar[0], bar[3]));
        return (
          <g key={i}>
            <line x1={x(i)} x2={x(i)} y1={y(bar[1])} y2={y(bar[2])} stroke={color} />
            <rect
              x={x(i) - candleW / 2}
              y={bodyTop}
              width={candleW}
              height={Math.max(1, bodyBot - bodyTop)}
              fill={color}
            />
          </g>
        );
      })}
      {trade.issued && trade.entry !== undefined && trade.take !== undefined && trade.stop !== undefined && trade.exit !== undefined && trade.exit_i !== undefined ? (
        <g>
          <Level y={y(trade.entry)} left={left} right={width - right} color={theme.accent.primary} label="вход" />
          <Level y={y(trade.take)} left={left} right={width - right} color={up} label="тейк" />
          <Level y={y(trade.stop)} left={left} right={width - right} color={down} label="стоп" />
          <circle
            cx={x(trade.exit_i)}
            cy={y(trade.exit)}
            r={5}
            fill={(trade.net ?? 0) >= 0 ? up : down}
            stroke={theme.bg.editor}
          />
        </g>
      ) : null}
      <text x={left} y={height - 10} fill={theme.text.secondary} fontSize={12}>
        открытие
      </text>
      <text x={width - right} y={height - 10} textAnchor="end" fill={theme.text.secondary} fontSize={12}>
        закрытие
      </text>
      <text
        x={16}
        y={top + plotH / 2}
        fill={theme.text.secondary}
        fontSize={12}
        transform={`rotate(-90 16 ${top + plotH / 2})`}
        textAnchor="middle"
      >
        Цена mid
      </text>
    </svg>
  );
}

function Level({
  y,
  left,
  right,
  color,
  label,
}: {
  y: number;
  left: number;
  right: number;
  color: string;
  label: string;
}) {
  return (
    <g>
      <line x1={left} x2={right} y1={y} y2={y} stroke={color} strokeDasharray="4 3" />
      <text x={right - 4} y={y - 4} textAnchor="end" fill={color} fontSize={11}>
        {label}
      </text>
    </g>
  );
}
'''


def main() -> None:
    payload = json.loads(SRC.read_text(encoding="utf-8"))
    text = TEMPLATE.replace("__DATA__", json.dumps(payload, separators=(",", ":")))
    DST.write_text(text, encoding="utf-8")
    print(f"wrote {DST} bytes {DST.stat().st_size}")


if __name__ == "__main__":
    main()
