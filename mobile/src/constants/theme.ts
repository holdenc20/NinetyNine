/** Every colour, size and curve in the app. See docs/design.md for the reasons. */
import { Easing } from 'react-native-reanimated';

const light = {
  ground: '#F7B6A6',
  /** Flat areas on the ground, such as an empty place for a card. */
  panel: '#FBD3C8',
  ink: '#1D1A2B',
  /** Second-rank text, tinted from the ground. Never grey. */
  quiet: '#5C2F3B',
  action: '#2438C7',
  onAction: '#FFFFFF',
};

const dark: typeof light = {
  ground: '#241A33',
  panel: '#3A2B52',
  ink: '#FBEDE6',
  quiet: '#D6BFD0',
  action: '#F7B6A6',
  onAction: '#241A33',
};

export const themes = { light, dark };
export type Theme = typeof light;

/** Cards look the same in light and dark, like real ones. */
export const card = {
  face: '#FFFFFF',
  ink: '#1D1A2B',
  mark: '#2438C7',
  /** In suit order: diamonds, spades, hearts, clubs. */
  suits: ['#2438C7', '#1D1A2B', '#C4161C', '#0B6B3A'],
};

export const DISPLAY_FONT = 'DelaGothicOne-Regular';

export const space = { xs: 4, s: 8, m: 12, l: 16, xl: 24, xxl: 40 };
export const radius = { card: 7, control: 14 };
export const TOUCH = 44;

/** Starts fast and settles. For anything arriving or changing on its own. */
export const EASE_OUT = Easing.bezier(0.23, 1, 0.32, 1);
