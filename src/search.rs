//! Query parsing and result construction for the browse panel.

use std::cell::OnceCell;
use std::cmp::Ordering;
use std::collections::{HashMap, VecDeque};

use regex::{Regex, RegexBuilder};

use crate::platform;
use crate::scan::{SizeMetric, Sizes, Tree};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum BrowseMode {
    #[default]
    Files,
    Folders,
    KindsByFolder,
}

impl BrowseMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Files => "All Files",
            Self::Folders => "Largest Folders",
            Self::KindsByFolder => "File Kinds by Folder",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SortBy {
    Name,
    #[default]
    Size,
    Files,
    Modified,
    Owner,
    Permissions,
    HardLinks,
    Storage,
}

#[derive(Clone, Copy)]
pub struct Row {
    pub idx: usize,
    pub sizes: Sizes,
    pub files: u64,
}

/// Browse results. File and folder lists can hold millions of rows, so
/// they keep only node indices and read everything else from the tree.
/// Per-folder kind totals keep their sums.
pub enum Rows {
    Entries(Vec<u32>),
    Totals(Vec<Row>),
}

impl Rows {
    pub fn len(&self) -> usize {
        match self {
            Self::Entries(rows) => rows.len(),
            Self::Totals(rows) => rows.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get(&self, tree: &Tree, i: usize) -> Row {
        match self {
            Self::Entries(rows) => entry_row(tree, rows[i] as usize),
            Self::Totals(rows) => rows[i],
        }
    }

    pub fn indices(&self) -> Box<dyn Iterator<Item = usize> + '_> {
        match self {
            Self::Entries(rows) => Box::new(rows.iter().map(|&idx| idx as usize)),
            Self::Totals(rows) => Box::new(rows.iter().map(|row| row.idx)),
        }
    }
}

fn entry_row(tree: &Tree, idx: usize) -> Row {
    Row { idx, sizes: tree.entry_sizes(idx), files: u64::from(tree.nodes[idx].files) }
}

pub fn browse(
    tree: &Tree,
    mode: BrowseMode,
    kind: Option<u32>,
    query: &str,
    metric: SizeMetric,
    sort: SortBy,
    reverse: bool,
) -> Result<Rows, String> {
    let query = Query::parse(query)?;
    let entries = tree.descendants(0).filter(|&idx| {
        let node = &tree.nodes[idx];
        node.is_dir() == (mode == BrowseMode::Folders)
            && (node.is_dir() || kind.is_none_or(|kind| node.kind == kind))
            && query.matches(tree, idx, &OnceCell::new())
    });
    if mode == BrowseMode::KindsByFolder {
        let mut by_parent = HashMap::<usize, (Sizes, u64)>::new();
        for idx in entries {
            let node = &tree.nodes[idx];
            let totals = by_parent.entry(node.parent().unwrap_or(0)).or_default();
            totals.0 += node.sizes;
            totals.1 += 1;
        }
        let mut rows: Vec<Row> = by_parent
            .into_iter()
            .map(|(idx, (sizes, files))| Row { idx, sizes, files })
            .collect();
        rows.sort_unstable_by(|a, b| ordered(compare(tree, metric, sort, a, b), reverse).then_with(|| a.idx.cmp(&b.idx)));
        return Ok(Rows::Totals(rows));
    }

    let mut rows: Vec<u32> = entries.map(|idx| idx as u32).collect();
    type Key = fn(&Tree, usize, SizeMetric) -> u64;
    let key: Option<Key> = match sort {
        SortBy::Size => Some(|tree, idx, metric| tree.entry_sizes(idx).get(metric)),
        SortBy::Files => Some(|tree, idx, _| u64::from(tree.nodes[idx].files)),
        _ => None,
    };
    if let Some(key) = key {
        // Sizes can need a hard-link lookup, so read each once, largest first.
        let mut keyed: Vec<(u64, u32)> = rows.iter().map(|&idx| (key(tree, idx as usize, metric), idx)).collect();
        keyed.sort_unstable_by(|a, b| ordered(b.0.cmp(&a.0), reverse).then_with(|| a.1.cmp(&b.1)));
        rows = keyed.into_iter().map(|(_, idx)| idx).collect();
    } else {
        rows.sort_unstable_by(|&a, &b| {
            let (a, b) = (entry_row(tree, a as usize), entry_row(tree, b as usize));
            ordered(compare(tree, metric, sort, &a, &b), reverse).then_with(|| a.idx.cmp(&b.idx))
        });
    }
    Ok(Rows::Entries(rows))
}

fn ordered(order: Ordering, reverse: bool) -> Ordering {
    if reverse { order.reverse() } else { order }
}

fn compare(tree: &Tree, metric: SizeMetric, sort: SortBy, a: &Row, b: &Row) -> Ordering {
    let (first, second) = (&tree.nodes[a.idx], &tree.nodes[b.idx]);
    let details = |pick: fn(platform::EntryDetails) -> u32| {
        (tree.details(a.idx).map(pick), tree.details(b.idx).map(pick))
    };
    match sort {
        SortBy::Name => tree.name(a.idx).cmp(tree.name(b.idx)),
        SortBy::Size => b.sizes.get(metric).cmp(&a.sizes.get(metric)),
        SortBy::Files => b.files.cmp(&a.files),
        SortBy::Modified => second.mtime().cmp(&first.mtime()),
        SortBy::Owner => {
            let (x, y) = details(|d| d.owner);
            x.cmp(&y)
        }
        SortBy::Permissions => {
            let (x, y) = details(|d| u32::from(d.mode));
            x.cmp(&y)
        }
        SortBy::HardLinks => {
            let (x, y) = details(|d| d.links);
            y.cmp(&x)
        }
        SortBy::Storage => tree.details(a.idx).map(|d| d.storage).cmp(&tree.details(b.idx).map(|d| d.storage)),
    }
}

enum Query {
    Any,
    And(Vec<Self>),
    Or(Vec<Self>),
    Not(Box<Self>),
    Text(TextField, Pattern),
    Bytes(SizeMetric, Comparison, u64),
    Modified(Comparison, i64),
    IsFolder(bool),
}

#[derive(Clone, Copy)]
enum TextField {
    Name,
    Path,
    Kind,
}

enum Pattern {
    Contains(String),
    Regex(Regex),
}

impl Pattern {
    fn matches(&self, text: &str) -> bool {
        match self {
            Self::Contains(needle) => text.to_lowercase().contains(needle),
            Self::Regex(pattern) => pattern.is_match(text),
        }
    }
}

#[derive(Clone, Copy)]
enum Comparison {
    Less,
    AtMost,
    Equal,
    AtLeast,
    Greater,
}

impl Comparison {
    fn parse(value: &str) -> (Self, &str) {
        for (prefix, comparison) in [
            (">=", Self::AtLeast),
            ("<=", Self::AtMost),
            (">", Self::Greater),
            ("<", Self::Less),
            ("=", Self::Equal),
        ] {
            if let Some(rest) = value.strip_prefix(prefix) {
                return (comparison, rest);
            }
        }
        (Self::Equal, value)
    }

    fn matches<T: Ord>(self, left: T, right: T) -> bool {
        match self {
            Self::Less => left.cmp(&right).is_lt(),
            Self::AtMost => left.cmp(&right).is_le(),
            Self::Equal => left.cmp(&right).is_eq(),
            Self::AtLeast => left.cmp(&right).is_ge(),
            Self::Greater => left.cmp(&right).is_gt(),
        }
    }
}

#[derive(Debug, Eq, PartialEq)]
enum Token {
    Word(String),
    And,
    Or,
    Not,
    Open,
    Close,
}

fn tokenize(text: &str) -> Result<VecDeque<Token>, String> {
    let mut chars = text.chars().peekable();
    let mut result = VecDeque::new();
    while let Some(first) = chars.peek().copied() {
        if first.is_whitespace() {
            chars.next();
            continue;
        }
        let token = match first {
            '(' => {
                chars.next();
                Token::Open
            }
            ')' => {
                chars.next();
                Token::Close
            }
            _ => {
                let mut word = String::new();
                let mut quoted = false;
                let mut has_quotes = false;
                while let Some(c) = chars.peek().copied() {
                    if !quoted && (c.is_whitespace() || matches!(c, '(' | ')')) {
                        break;
                    }
                    chars.next();
                    match c {
                        '"' => {
                            quoted = !quoted;
                            has_quotes = true;
                        }
                        '\\' if quoted && chars.peek() == Some(&'"') => {
                            word.push(chars.next().unwrap());
                        }
                        _ => word.push(c),
                    }
                }
                if quoted {
                    return Err("Close the quoted search term".into());
                }
                match word.to_ascii_uppercase().as_str() {
                    "AND" if !has_quotes => Token::And,
                    "OR" if !has_quotes => Token::Or,
                    "NOT" if !has_quotes => Token::Not,
                    _ => Token::Word(word),
                }
            }
        };
        result.push_back(token);
        if result.len() > 96 {
            return Err("Search is limited to 96 terms and operators".into());
        }
    }
    Ok(result)
}

impl Query {
    fn parse(text: &str) -> Result<Self, String> {
        if text.len() > 4096 {
            return Err("Search is limited to 4,096 bytes".into());
        }
        let mut tokens = tokenize(text)?;
        if tokens.is_empty() {
            return Ok(Self::Any);
        }
        let query = Self::parse_or(&mut tokens)?;
        if !tokens.is_empty() {
            return Err("Unexpected closing parenthesis".into());
        }
        Ok(query)
    }

    fn parse_or(tokens: &mut VecDeque<Token>) -> Result<Self, String> {
        let first = Self::parse_and(tokens)?;
        if tokens.front() != Some(&Token::Or) {
            return Ok(first);
        }
        let mut terms = vec![first];
        while tokens.front() == Some(&Token::Or) {
            tokens.pop_front();
            terms.push(Self::parse_and(tokens)?);
        }
        Ok(Self::Or(terms))
    }

    fn parse_and(tokens: &mut VecDeque<Token>) -> Result<Self, String> {
        let first = Self::parse_term(tokens)?;
        if matches!(tokens.front(), None | Some(Token::Or | Token::Close)) {
            return Ok(first);
        }
        let mut terms = vec![first];
        while !matches!(tokens.front(), None | Some(Token::Or | Token::Close)) {
            if tokens.front() == Some(&Token::And) {
                tokens.pop_front();
            }
            terms.push(Self::parse_term(tokens)?);
        }
        Ok(Self::And(terms))
    }

    fn parse_term(tokens: &mut VecDeque<Token>) -> Result<Self, String> {
        match tokens.pop_front() {
            Some(Token::Not) => Ok(Self::Not(Box::new(Self::parse_term(tokens)?))),
            Some(Token::Open) => {
                let query = Self::parse_or(tokens)?;
                if tokens.pop_front() != Some(Token::Close) {
                    return Err("Close the parenthesized search".into());
                }
                Ok(query)
            }
            Some(Token::Word(word)) => Self::parse_word(&word),
            _ => Err("Expected a search term".into()),
        }
    }

    fn parse_word(word: &str) -> Result<Self, String> {
        let (field, value) = word.split_once(':').unwrap_or(("", word));
        let field = field.to_ascii_lowercase();
        match field.as_str() {
            "size" | "allocated" => {
                let (op, value) = Comparison::parse(value);
                let size = parse_size(value).ok_or("Use a size such as 100MiB")?;
                let metric = if field == "allocated" {
                    SizeMetric::Allocated
                } else {
                    SizeMetric::Logical
                };
                Ok(Self::Bytes(metric, op, size))
            }
            "modified" => {
                let (op, value) = Comparison::parse(value);
                Ok(Self::Modified(
                    op,
                    parse_date(value).ok_or("Use a date such as 2026-01-31")?,
                ))
            }
            "type" => match value.to_ascii_lowercase().as_str() {
                "file" => Ok(Self::IsFolder(false)),
                "folder" | "dir" | "directory" => Ok(Self::IsFolder(true)),
                _ => Err("Use type:file or type:folder".into()),
            },
            "path" | "path-re" => text_query(TextField::Path, value, field == "path-re"),
            "kind" => text_query(TextField::Kind, value, false),
            "name" | "re" => text_query(TextField::Name, value, field == "re"),
            _ if word.eq_ignore_ascii_case("=file") => Ok(Self::IsFolder(false)),
            _ if word.eq_ignore_ascii_case("=folder") || word.eq_ignore_ascii_case("=dir") => {
                Ok(Self::IsFolder(true))
            }
            "" if value.starts_with(['<', '>']) => {
                let (op, value) = Comparison::parse(value);
                let size = parse_size(value).ok_or("Use a size such as >=100MiB")?;
                Ok(Self::Bytes(SizeMetric::Logical, op, size))
            }
            _ => text_query(TextField::Name, word, false),
        }
    }

    fn matches(&self, tree: &Tree, idx: usize, path: &OnceCell<String>) -> bool {
        let node = &tree.nodes[idx];
        match self {
            Self::Any => true,
            Self::And(terms) => terms.iter().all(|term| term.matches(tree, idx, path)),
            Self::Or(terms) => terms.iter().any(|term| term.matches(tree, idx, path)),
            Self::Not(term) => !term.matches(tree, idx, path),
            Self::Text(field, pattern) => match field {
                TextField::Name => pattern.matches(&tree.name(idx).to_string_lossy()),
                TextField::Path => pattern
                    .matches(path.get_or_init(|| tree.path(idx).to_string_lossy().into_owned())),
                TextField::Kind => pattern.matches(tree.kind_name(idx)),
            },
            Self::Bytes(metric, op, size) => op.matches(tree.entry_sizes(idx).get(*metric), *size),
            Self::Modified(op, day) => {
                node.mtime() != 0 && op.matches(node.mtime().div_euclid(86_400), *day)
            }
            Self::IsFolder(is_folder) => node.is_dir() == *is_folder,
        }
    }
}

fn text_query(field: TextField, text: &str, explicit_regex: bool) -> Result<Query, String> {
    if text.is_empty() {
        return Err("Enter a value for the search term".into());
    }
    let pattern = if explicit_regex || text.contains(['*', '?']) {
        let raw;
        let expression = if explicit_regex {
            text
        } else {
            raw = format!(
                "^{}$",
                regex::escape(text).replace(r"\*", ".*").replace(r"\?", ".")
            );
            &raw
        };
        Pattern::Regex(
            RegexBuilder::new(expression)
                .case_insensitive(true)
                .size_limit(1 << 20)
                .build()
                .map_err(|error| error.to_string())?,
        )
    } else {
        Pattern::Contains(text.to_lowercase())
    };
    Ok(Query::Text(field, pattern))
}

fn parse_size(text: &str) -> Option<u64> {
    let split = text
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(text.len());
    let (amount, unit) = text.split_at(split);
    let scale = match unit.to_ascii_lowercase().as_str() {
        "" | "b" => 1,
        "kb" => 1000,
        "mb" => 1_000_000,
        "gb" => 1_000_000_000,
        "tb" => 1_000_000_000_000,
        "k" | "kib" => 1 << 10,
        "m" | "mib" => 1 << 20,
        "g" | "gib" => 1 << 30,
        "t" | "tib" => 1 << 40,
        _ => return None,
    };
    let (whole, fraction) = amount.split_once('.').unwrap_or((amount, ""));
    let whole: u64 = whole.parse().ok()?;
    let fractional = if fraction.is_empty() {
        0
    } else {
        let denominator = 10_u128.checked_pow(u32::try_from(fraction.len()).ok()?)?;
        fraction.parse::<u128>().ok()?.checked_mul(scale as u128)? / denominator
    };
    whole
        .checked_mul(scale)?
        .checked_add(u64::try_from(fractional).ok()?)
}

fn parse_date(date: &str) -> Option<i64> {
    let (year, tail) = date.split_once('-')?;
    let (month, day) = tail.split_once('-')?;
    let (year, month, day) = (
        year.parse::<i64>().ok()?,
        month.parse::<usize>().ok()?,
        day.parse::<i64>().ok()?,
    );
    let leap = |year: i64| year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let months = [
        31,
        28 + i64::from(leap(year)),
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    if !(1970..=9999).contains(&year)
        || !(1..=12).contains(&month)
        || !(1..=months[month - 1]).contains(&day)
    {
        return None;
    }
    let previous_years: i64 = (1970..year).map(|year| 365 + i64::from(leap(year))).sum();
    Some(previous_years + months[..month - 1].iter().sum::<i64>() + day - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scan::{Progress, scan};

    #[test]
    fn parses_boolean_queries_and_validates_units_and_dates() {
        let query =
            Query::parse(r#"path:"test data" (*.txt OR re:"^(notes|todo)") NOT allocated:<2KiB"#);
        assert!(matches!(query.unwrap(), Query::And(terms) if terms.len() == 3));
        for invalid in [
            "foo OR",
            "(foo",
            "NOT",
            "re:[",
            "modified:2026-02-29",
            "size:>100xb",
        ] {
            assert!(Query::parse(invalid).is_err(), "{invalid}");
        }
        assert_eq!(parse_date("1970-01-02"), Some(1));
        assert_eq!(parse_date("2000-02-29"), Some(11016));
        assert_eq!(parse_size("1.5MiB"), Some(1_572_864));
    }

    #[test]
    fn filters_files_and_groups_the_matches_by_folder() {
        use std::fs;

        let root = std::env::temp_dir().join(format!("dinv-browse-test-{}", std::process::id()));
        let folder = root.join("selected folder");
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join("log1.txt"), vec![1; 4096]).unwrap();
        fs::write(folder.join("log2.txt"), vec![1; 2048]).unwrap();
        fs::write(folder.join("log3.bin"), vec![1; 8192]).unwrap();
        fs::write(root.join("log4.txt"), vec![1; 8192]).unwrap();
        let tree = scan(&root, &Progress::default()).unwrap();
        let query = r#"path:"selected folder" re:"^log[0-9]" (*.txt OR *.doc) size:>=2KiB"#;
        let find = |mode| {
            browse(
                &tree,
                mode,
                None,
                query,
                SizeMetric::Logical,
                SortBy::Size,
                false,
            )
            .unwrap()
        };

        let files = find(BrowseMode::Files);
        assert_eq!(files.len(), 2);
        assert_eq!(files.get(&tree, 0).sizes.logical, 4096);
        let folders = find(BrowseMode::KindsByFolder);
        assert_eq!(folders.len(), 1);
        let folder_row = folders.get(&tree, 0);
        assert_eq!(tree.path(folder_row.idx), folder);
        assert_eq!((folder_row.files, folder_row.sizes.logical), (2, 6144));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn compact_rows_sort_by_size_name_and_reverse() {
        let kind = crate::scan::KindStat { name: ".txt".into(), sizes: Sizes::default(), count: 3, color: [0; 3] };
        let mut tree = Tree::synthetic(vec![kind]);
        for (name, size) in [("b.txt", 20), ("a.txt", 30), ("c.txt", 10)] {
            tree.push_child(0, name, Sizes { allocated: size, logical: size }, 0);
        }
        let names = |sort, reverse| {
            let rows = browse(&tree, BrowseMode::Files, None, "", SizeMetric::Logical, sort, reverse).unwrap();
            rows.indices().map(|idx| tree.name(idx).to_string_lossy().into_owned()).collect::<Vec<_>>()
        };
        assert_eq!(names(SortBy::Size, false), ["a.txt", "b.txt", "c.txt"]);
        assert_eq!(names(SortBy::Size, true), ["c.txt", "b.txt", "a.txt"]);
        assert_eq!(names(SortBy::Name, false), ["a.txt", "b.txt", "c.txt"]);
        // Equal file counts keep scan order.
        assert_eq!(names(SortBy::Files, false), ["b.txt", "a.txt", "c.txt"]);
    }
}
