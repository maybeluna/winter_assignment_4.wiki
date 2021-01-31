# EDA

## EDA란?

데이터 그 자체에 적성과 특성을 육안으로 확인하는 과정  
즉, 데이터 분석하는 기술적 접근은 많지만 기술적 관점을 강조하다보니 데이터 그 자체에 소홀해지는 경향이 생겨 **데이터 그 자체**만으로부터 인사이트를 얻어내는 접근법을 뜻한다. 
- 시각화 과정 포함
- 통계적 수치 사용
- Numpy, Pandas 등에 쓰인 여러 컨테이너들을 사용

## EDA Process

1. 분석의 목적(분석 결과를 명확히 하기)과 변수(column ex. 의미, 타입 등) 확인
2. 데이터 전체적으로 살펴보기 (상관관계, 결측치, 데이터 사이즈 등 파악)
3. 데이터의 개별 속성 파악하기 (개별 속성들이 적절하게 매칭되어 있는지 파악 등)

## EDA Example - with Titanic

### 0. 라이브러리 준비
```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

%matplotlib inline

titanic_df = pd.read_csv("./../titanic/train.csv")
```

### 1. 분석의 목적과 변수 확인
- 타이타닉 호의 생존자들은 어떤 특징을 가진 사람들일까?

```python
# 상위 5개 데이터만 확인
titanic_df.head(5)

# 각 칼럼의 데이터 타입 확인하기
titanic_df.dtypes
```

### 2. 데이터 전체적으로 살펴보기

```python
# 데이터 전체 정보를 얻는 함수: .describe()
titanic_df.describe() ## 수치형 데이터 요약만을 제공

# 상관계수 확인
titanic_df.corr()
## Correlation is NOT Causation
## 상관성 :A up, B up, ...
## 인관성: A -> B

# 결측치 확인
titanic_df.isnull()
titanic_df.isnull().sum()
## Age, Cabin, Embarked에서 결측치 발견~!
```

### 3. 데이터의 개별 속성 파악하기

**Survived Column**
```python
# 생존자, 사망자 명수는?
titanic_df.head(5)
titanic_df['Survived'].head(5)
titanic_df['Survived'].sum()
titanic_df['Survived'].value_counts() ## 각 데이터가 몇 번 등장했는 지 알 수 있음

# 생존자, 사망자 수 Barplot으로 그려보기 sns.countplot()
sns.countplot(x='Survived', data=titanic_df)
plt.show()
```

**Pclass**
```python
# Pclass에 따른 인원 파악
titanic_df[['Pclass', 'Survived']]
titanic_df[['Pclass', 'Survived']].groupby(['Pclass'])
titanic_df[['Pclass', 'Survived']].groupby(['Pclass']).count()

# 생존자 인원 파악
titanic_df[['Pclass', 'Survived']].groupby(['Pclass']).sum()

# 생존 비율
titanic_df[['Pclass', 'Survived']].groupby(['Pclass']).mean()
### 'Pclass'와 'Survived'와 상관관계가 존재한다.

# 시각적으로 'Pclass'와 'Survived' 사이의 상관관계 알아보기
sns.heatmap(titanic_df[['Pclass', 'Survived']].groupby(['Pclass']).mean())
plt.plot()
```

**Sex**
```python
# Sex에 따른 인원 파악
titanic_df[['Sex', 'Survived']]
titanic_df.groupby(['Sex', 'Survived'])['Survived'].count()

# 시각적으로 'Sex'와 'Survived' 사이의 상관관계 알아보기
sns.catplot(x='Sex',col='Survived' ,kind='count', data=titanic_df) ## col으로 매개변수 설정
plt.show()
```

**Age**  
*Remind: 결측치 존재*
```python
# Age column 파악
titanic_df.describe()['Age']
```

**subplot**  
- subplot은 어떤 ploting 하는 경우 여러 개의 plot을 한번에 보여줄 때 사용
- subplot(가로, 세로) 가로에는 몇 개 세로에는 몇 개의 plot을 그릴 지 설정
**figsize**  
- figure(그래프에 대한 도면) -> axis(figure 안에 있는 각각의 x축과 y축에 있는 틀) -> plot(틀 위에 plot을 그려짐)

```python
# Survivied, Age의 경향성
fig, ax = plt.subplots(1, 1, figsize=(10, 5))
sns.kdeplot(x=titanic_df[titanic_df.Survived == 1]['Age'], ax=ax)
sns.kdeplot(x=titanic_df[titanic_df.Survived == 0]['Age'], ax=ax)
plt.legend(['Survived', 'Dead'])
plt.show()
```

**Sex + Pclass vs Survived**
```python
sns.catplot(x='Pclass', y='Survived',hue='Sex', kind='point', data=titanic_df)
plt.show()
```

**Age + Pclass**
```python
titanic_df['Age'][titanic_df.Pclass == 1].plot(kind='kde')
titanic_df['Age'][titanic_df.Pclass == 2].plot(kind='kde')
titanic_df['Age'][titanic_df.Pclass == 3].plot(kind='kde')

plt.legend(['1st', '2nd', '3rd'])
plt.show()
```