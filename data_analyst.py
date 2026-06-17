import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI
import base64
import io

# 加载 .env
load_dotenv("D:/superfox-aistudy/.env")

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class DataAnalyst:
    """个人数据分析师"""
    
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com"
        )
        self.df = None
        self.data_info = None
        self.chart_folder = "project_analyst/charts"
        os.makedirs("project_analyst/data", exist_ok=True)
        os.makedirs("data", exist_ok=True)
    
    def load_sample_data(self):
        """生成示例数据"""
        import numpy as np
        np.random.seed(42)
        
        dates = pd.date_range('2026-01-01', periods=100, freq='D')
        data = {
            '日期': dates,
            '销售额': np.random.normal(5000, 1000, 100).round(2) + np.linspace(0, 2000, 100),
            '订单量': (np.random.poisson(50, 100) + np.linspace(0, 30, 100)).astype(int),
            '客户数': np.random.randint(20, 80, 100),
            '转化率': np.random.beta(2, 5, 100).round(3)
        }
        self.df = pd.DataFrame(data)
        self.df.to_csv("data/sample_data.csv", index=False)
        self._update_data_info()
        return {"success": True, "rows": len(self.df), "columns": len(self.df.columns)}
    
    def load_file(self, file_path):
        """加载 CSV 或 Excel 文件"""
        try:
            if file_path.endswith('.csv'):
                self.df = pd.read_csv(file_path, encoding='utf-8')
            elif file_path.endswith(('.xlsx', '.xls')):
                self.df = pd.read_excel(file_path)
            else:
                return {"error": "不支持的文件格式，请使用 CSV 或 Excel"}
            self._update_data_info()
            return {"success": True, "rows": len(self.df), "columns": len(self.df.columns)}
        except Exception as e:
            return {"error": f"加载失败: {str(e)}"}
    
    def _update_data_info(self):
        """更新数据信息"""
        if self.df is not None:
            self.data_info = {
                "shape": self.df.shape,
                "columns": self.df.columns.tolist(),
                "dtypes": self.df.dtypes.to_dict(),
                "head": self.df.head(5).to_string(),
                "describe": self.df.describe().to_string()
            }
    
    def get_info(self):
        """获取数据信息"""
        if self.df is None:
            return "⚠️ 请先加载数据"
        return self.data_info
    
    def generate_insights(self):
        """使用 AI 生成数据分析洞察"""
        if self.df is None:
            return "⚠️ 请先加载数据"
        
        # 准备数据摘要
        num_cols = self.df.select_dtypes(include=['float64', 'int64']).columns
        summary = f"数据形状：{self.df.shape[0]}行 × {self.df.shape[1]}列\n"
        summary += f"列名：{', '.join(self.df.columns.tolist())}\n\n"
        summary += "数值列统计：\n"
        for col in num_cols:
            summary += f"{col}: 均值={self.df[col].mean():.2f}, "
            summary += f"最大={self.df[col].max():.2f}, 最小={self.df[col].min():.2f}\n"
        
        prompt = f"""
你是数据分析专家。请分析以下数据并生成洞察报告：

{summary}

请按以下格式输出：
1. 数据概览（2句话）
2. 关键发现（3-5个要点，用emoji标记）
3. 趋势分析（如果有时间列）
4. 业务建议（3个具体建议）
"""
        response = self.llm.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5
        )
        return response.choices[0].message.content
    
    def create_charts(self):
        """生成可视化图表"""
        if self.df is None:
            return {"error": "请先加载数据"}
        
        charts = []
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        num_cols = self.df.select_dtypes(include=['float64', 'int64']).columns
        
        # 1. 数值分布图
        if len(num_cols) > 0:
            fig, axes = plt.subplots(1, min(len(num_cols), 3), figsize=(15, 5))
            if len(num_cols) == 1:
                axes = [axes]
            for i, col in enumerate(num_cols[:3]):
                self.df[col].hist(ax=axes[i], bins=20, color='steelblue', edgecolor='black')
                axes[i].set_title(f'{col} 分布')
                axes[i].set_xlabel(col)
                axes[i].set_ylabel('频次')
            plt.tight_layout()
            filename = f"{self.chart_folder}/distribution_{timestamp}.png"
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            plt.close()
            charts.append({"name": "数值分布", "file": filename})
        
        # 2. 时间趋势图
        date_cols = [c for c in self.df.columns if '日期' in c or '时间' in c or 'date' in c.lower()]
        if date_cols and len(num_cols) > 0:
            self.df[date_cols[0]] = pd.to_datetime(self.df[date_cols[0]])
            fig, ax = plt.subplots(figsize=(12, 5))
            for col in num_cols[:3]:
                ax.plot(self.df[date_cols[0]], self.df[col], label=col, marker='o', markersize=3)
            ax.set_title('时间趋势分析')
            ax.set_xlabel(date_cols[0])
            ax.set_ylabel('数值')
            ax.legend()
            ax.grid(True, alpha=0.3)
            filename = f"{self.chart_folder}/trend_{timestamp}.png"
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            plt.close()
            charts.append({"name": "时间趋势", "file": filename})
        
        # 3. 相关性热力图
        if len(num_cols) >= 2:
            fig, ax = plt.subplots(figsize=(8, 6))
            corr = self.df[num_cols].corr()
            sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, ax=ax)
            ax.set_title('特征相关性热力图')
            filename = f"{self.chart_folder}/correlation_{timestamp}.png"
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            plt.close()
            charts.append({"name": "相关性分析", "file": filename})
        
        return charts
    
    def ask_question(self, question):
        """向数据提问"""
        if self.df is None:
            return "⚠️ 请先加载数据"
        
        context = f"""
数据信息：
- 形状：{self.df.shape[0]}行 × {self.df.shape[1]}列
- 列名：{', '.join(self.df.columns.tolist())}

前5行数据：
{self.df.head(5).to_string()}

统计摘要：
{self.df.describe().to_string()}
"""
        prompt = f"""
你是数据分析助手。基于以下数据回答用户问题。

{context}

用户问题：{question}

请基于数据给出准确、具体的回答。
"""
        response = self.llm.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )
        return response.choices[0].message.content

def main():
    analyst = DataAnalyst()
    
    # 检查是否有示例数据
    if os.path.exists("data/sample_data.csv"):
        result = analyst.load_file("data/sample_data.csv")
        if result.get("success"):
            print(f"✅ 已加载示例数据: {result['rows']}行 × {result['columns']}列")
    
    while True:
        print("\n" + "=" * 60)
        print("📊 个人数据分析师")
        print("=" * 60)
        print(f"当前数据: {len(analyst.df) if analyst.df is not None else '未加载'} 行")
        print("-" * 60)
        print("命令：")
        print("  sample → 加载示例数据")
        print("  load [文件路径] → 加载 CSV 或 Excel")
        print("  info → 查看数据信息")
        print("  insights → 生成 AI 洞察")
        print("  chart → 生成图表")
        print("  ask [问题] → 向数据提问")
        print("  quit → 退出")
        print("-" * 60)
        
        cmd = input("\n请输入: ").strip()
        
        if cmd == "quit":
            print("👋 再见！")
            break
        elif cmd == "sample":
            result = analyst.load_sample_data()
            if result.get("success"):
                print(f"✅ 已生成示例数据: {result['rows']}行 × {result['columns']}列")
                print("📁 已保存到 data/sample_data.csv")
        elif cmd.startswith("load "):
            file_path = cmd[5:].strip()
            result = analyst.load_file(file_path)
            if result.get("success"):
                print(f"✅ 加载成功: {result['rows']}行 × {result['columns']}列")
            else:
                print(f"❌ {result.get('error')}")
        elif cmd == "info":
            info = analyst.get_info()
            if isinstance(info, str):
                print(info)
            else:
                print("\n📊 数据信息：")
                print(f"  行数：{info['shape'][0]}")
                print(f"  列数：{info['shape'][1]}")
                print(f"\n列信息：\n{info['dtypes']}")
                print(f"\n统计摘要：\n{info['describe']}")
        elif cmd == "insights":
            insights = analyst.generate_insights()
            print("\n" + "=" * 60)
            print("📝 AI 洞察报告")
            print("=" * 60)
            print(insights)
        elif cmd == "chart":
            charts = analyst.create_charts()
            if isinstance(charts, dict) and "error" in charts:
                print(f"❌ {charts['error']}")
            else:
                print(f"\n📊 已生成 {len(charts)} 个图表：")
                for chart in charts:
                    print(f"  - {chart['name']}: {chart['file']}")
                print("📁 图表已保存到 charts/ 文件夹")
        elif cmd.startswith("ask "):
            question = cmd[4:].strip()
            if not question:
                print("⚠️ 请输入问题")
                continue
            print(f"\n🤔 分析中...")
            answer = analyst.ask_question(question)
            print(f"\n💬 {answer}")
        else:
            print("⚠️ 未知命令，输入 quit 退出")

if __name__ == "__main__":
    main()