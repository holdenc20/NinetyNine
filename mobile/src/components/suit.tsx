import Svg, { Circle, G, Path } from 'react-native-svg';

/**
 * The suits, drawn so that their round parts count what they bid: a club has
 * three circles, a heart two, a spade one, and a diamond is all straight lines.
 */
const SHAPES: { rounds: [number, number, number][]; path: string }[] = [
  { rounds: [], path: 'M12 1 20.5 12 12 23 3.5 12Z' },
  { rounds: [[12, 12.2, 6.9]], path: 'M12 0.8 17.49 8.02 12 14 6.51 8.02ZM10.9 16h2.2l2.3 7H8.6Z' },
  { rounds: [[6.9, 8.3, 5.4], [17.1, 8.3, 5.4]], path: 'M2.81 11.82 12 22.5 21.19 11.82 17 7 12 8.4 7 7Z' },
  { rounds: [[12, 6.2, 5.1], [5.9, 14, 5.1], [18.1, 14, 5.1]], path: 'M9 9h6l.6 4-.9 2 1.7 8H7.6l1.7-8-.9-2Z' },
];

type Props = {
  suit: number;
  size: number;
  color: string;
  /** Punch a hole in each circle, to make them easy to count. */
  counted?: string;
};

export function Suit({ suit, size, color, counted }: Props) {
  const { rounds, path } = SHAPES[suit];
  return (
    <Svg width={size} height={size} viewBox="0 0 24 24" accessible={false}>
      <G fill={color}>
        <Path d={path} />
        {rounds.map(([cx, cy, r]) => (
          <Circle key={`${cx}`} cx={cx} cy={cy} r={r} />
        ))}
      </G>
      {counted &&
        rounds.map(([cx, cy, r]) => <Circle key={`${cx}`} cx={cx} cy={cy} r={r * 0.44} fill={counted} />)}
    </Svg>
  );
}
