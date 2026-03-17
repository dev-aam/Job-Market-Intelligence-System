import argparse

from src.job_skill_analyzer import JobSkillAnalyzer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze trending skills from job postings CSV.")
    parser.add_argument("--csv_path", required=True, help="Path to job postings CSV file")
    parser.add_argument("--role", required=True, help="Role keyword to filter (e.g., 'AI Engineer')")
    parser.add_argument("--output_csv", default="outputs/top_skills.csv", help="Path to save top skills CSV")
    parser.add_argument("--plot_path", default="outputs/top_skills.png", help="Path to save skill bar chart")
    parser.add_argument(
        "--wordcloud_path",
        default="outputs/top_skills_wordcloud.png",
        help="Path to save optional word cloud image",
    )
    parser.add_argument("--top_n", type=int, default=20, help="Number of top skills/terms to show")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    analyzer = JobSkillAnalyzer()
    analyzer.run_pipeline(
        csv_path=args.csv_path,
        role_keyword=args.role,
        output_csv=args.output_csv,
        plot_path=args.plot_path,
        wordcloud_path=args.wordcloud_path,
        top_n=args.top_n,
    )


if __name__ == "__main__":
    main()
