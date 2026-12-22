import { isTeam } from './teams';

export const NAME_LIMIT = 28;
export const PRIVATE_LIMIT = 100;
export const respectful = 'Choose another display name. Keep it free of slurs and offensive language.';

export function cleanName(name) {
  return typeof name === 'string' ? name.normalize('NFKC').replace(/\s+/gu, ' ').trim() : '';
}

// Match a folded copy only. Keep the fan's spelling, accents and punctuation for display.
// Keep these checks aligned with database/fan_signup.sql.
const symbols = [...'0134578@$!|аеіорсхуѕ'];
const letters = [...'oieastbasiiaeiopcxys'];
const substitutions = new Map(symbols.map((c, i) => [c, letters[i]]));
const blocked = /n+i+g{2,}(a+|e+r+|uh+|ah+)|^nigerr+$|f+a+g+o+t+|^k+i+k+e+s?$|white(power|suprem)|heilhitler|siegheil|kukluxklan|nazipower|killall(blacks?|whites?|jews?|gays?|muslims?)|gas(the)?jews|go(backtoafrica|killyourself)|f+u+c+k+|b+i+t+c+h+|a+s+s+h+o+l+e+|motherfkr|bullshit|cocksucker|dickhead|s+h+i+t+(head|face|ty|lord|show)?$|retard(ed)?|tranny|wetback|beaner|raghead|sandnig|chink(s|$)/;
const words = /(^| )(kkk|nazi|nazis|coon|spic|gook|dyke|fag|fags|slut|whore|cunt|shit|shitty|pussy|ass|bastard|dick|cock|porn|hitler|rape|rapist|pedo|kys)( |$)/;

export function displayError(raw) {
  const name = cleanName(raw);
  if (!name || name.length > NAME_LIMIT) return 'Enter a name of 1 to 28 characters.';
  if (/[\p{Cc}\p{Cf}]/u.test(name)) return 'Remove invisible or control characters from your display name.';
  const lower = name.normalize('NFKD').toLowerCase().replace(/\p{M}/gu, '');
  const folded = Array.from(lower,
    char => substitutions.get(char) ?? char).join('').replace(/[^a-z]+/g, ' ');
  const compact = folded.replaceAll(' ', '');
  if (blocked.test(compact) || words.test(folded) || words.test(compact)
      || words.test(lower.replace(/[^a-z]+/g, ' '))) return respectful;
  return '';
}

export function privateError(raw) {
  const name = cleanName(raw);
  return name && name.length <= PRIVATE_LIMIT && /\p{L}/u.test(name) && !/\p{Cc}/u.test(name)
    ? '' : 'Enter your real name, up to 100 characters.';
}

export function signupFields({ realName, name, team }) {
  const error = privateError(realName) || displayError(name);
  if (error) throw Error(error);
  if (!isTeam(team)) throw Error('Choose your favorite team.');
  return { real_name: cleanName(realName), name: cleanName(name), favorite_team: team };
}
