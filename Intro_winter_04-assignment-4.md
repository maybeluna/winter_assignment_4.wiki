# 인트로 팀 겨울 학기 과제 4

## 1. 본문에서 언급된 Feature를 제외하고 유의미한 Feature를 1개 이상 찾아봅시다.
**Hint : Fare? Sibsp? Parch?**

```python
titanic_df[['Fare', 'Survived']]
titanic_df[['Fare', 'Survived']].groupby(['Fare']).sum() ## Fare은 이산형 변수임을 고려했어야 함

fig, ax = plt.subplots(1, 1, figsize=(15, 5))
sns.kdeplot(x=titanic_df[titanic_df.Survived == 1]['Fare'], ax=ax)
sns.kdeplot(x=titanic_df[titanic_df.Survived == 0]['Fare'], ax=ax)
plt.legend(['Survived', 'Dead'])
plt.show()
### Fare 0 ~ 50 사이가 가장 많이 사망 그 외에는 생존자가 사망자 역전

fig, ax = plt.subplots(1, 1, figsize=(15, 5))
sns.kdeplot(x=titanic_df['Fare'])
plt.show()
### Dead와 Survived가 둘 다 높은 구간의 경우 단순히 그 구간에 사람이 많은 것으로 판별
### 그러나 낮은 Fare의 경우 왜 Survived가 높은 것인지 의문?

fig, ax = plt.subplots(1, 1, figsize=(15, 5))
sns.kdeplot(x=titanic_df[titanic_df.Sex == 'male']['Fare'], ax=ax)
sns.kdeplot(x=titanic_df[titanic_df.Sex == 'female']['Fare'], ax=ax)
plt.legend(['Male', 'Female'])
plt.show()
### 낮은 Fare의 경우 여성이 많아 위 같은 방향성이 나온 것으로 판단된다.
```

```python
titanic_df[['Embarked', 'Survived']].groupby(['Embarked']).mean()
### Cherbourg, Queenstown, Southampton 세 항구 중 Cherbourg가 유난히 높은 생존률을 보이고 있음

sns.catplot(x='Pclass', y='Embarked', kind='point', data=titanic_df)
plt.show()
### Cherbourg의 경우 높은 등급의 좌석을 가진 사람이 많기 때문에 위와 같은 상관관계가 나온 듯 하다.
```

**과제 1**  
> 과제 1의 경우 운임 요금과 승선 장소에 따라 생존 정도를 알아보았습니다.  
하나의 데이터로만 판별되는 것은 없으며 데이터 전체가 엮여 있는 것을 깨닫게 되었습니다.

## 2. Kaggle에서 Dataset을 찾고, 이 Dataset에서 유의미한 Feature를 3개 이상 찾고 이를 시각화 해봅시다.
**Hint**
1. 데이터를 톺아봅시다.
    - 각 데이터는 어떤 자료형을 가지고 있나요?
    - 데이터에 결측치는 없나요? 있다면 어떻게 메워줄까요?
    - 데이터의 자료형을 바꿔줄 필요가 있나요? (ex. 범주형의 One-hot encoding)
2. 데이터에 대한 가설을 세워봅시다.
    - 가설은 개인의 경험에 의해서 도출되어도 상관없습니다.
    - 가설은 명확할 수록 좋습니다.
3. 가설을 검증하기 위한 증거를 찾아봅시다.
    - 이 증거는 한 눈에 보이지 않을 수 있습니다. 우리가 다룬 여러 Technique를 써줘야합니다.
    - `.gorupby()`를 통해서 그룹화된 정보에 통계량을 도입하면 어떨까요?
    - `.merge()`를 통해서 두 개 이상의 dataFrame을 합치면 어떨가요?
    - 시각화를 통해 일목요연하게 보여주면 더 좋은 자료가 됩니다.

```python
student_perform = pd.read_csv("./../StudentsPerformance/StudentsPerformance.csv")
student_perform.head(5) ## 데이터 살펴보기
student_perform.dtypes ## 데이터 타입 알아보기
student_perform.isnull().sum() ## 결측치 확인

student_perform['average'] = student_perform.mean(axis=1) # 과목 평균 내보기
```

```python
# 1. 점심 식사를 먹지 않았을 경우 성적에 악영향을 끼칠 것이다.

fig, ax = plt.subplots(1, 1, figsize=(15, 5))
sns.kdeplot(x=student_perform[student_perform.lunch == 'standard']['average'], ax=ax)
sns.kdeplot(x=student_perform[student_perform.lunch == 'free/reduced']['average'], ax=ax)
plt.title('Relationship between lunch and score')
plt.legend(['standard', 'free/reduced'])
plt.show()
### 실제로 밥을 먹은 학생의 성적 평균 분포가 높은 쪽으로 치우쳐져있다.
```

```python
# 2. 수학이란 논리에 의해 규칙을 발견하는 학문으로 논리를 파악하기 위한 읽기 성적과 상관관계가 있을 것으로 예상된다!

student_perform.corr()
### 실제로 상관계수가 과목들 간 전부 0.5 이상으로 높은 편이다.

sns.relplot(data=student_perform, x="math score", y="reading score", size = 1, color = 'violet')
plt.title('Scatter of math and reading score')

plt.xlabel('math score')
plt.ylabel('reading score')

plt.show
### 산점도 상에서 높은 양의 상관관계를 보임을 알 수 있다.
```

```python
# 3. 부모의 교육 수준이 높을수록 성적이 높을 것이다.

student_perform['parental level of education'].value_counts()

student_perform[['parental level of education', 'average']].groupby(['parental level of education']).count()
student_perform[['parental level of education', 'average']].groupby(['parental level of education']).mean()

### 대략 학력이 높으면 성적 수준이 높아보이지만 한눈에 알아보기 쉽지 않다.

parental_edu_level = {"some high school" : 1, "high school" : 2, "some college" : 3, "associate's degree" : 4, "bachelor's degree" : 5, "master's degree" : 6}
student_performance = student_perform.replace({'parental level of education' : parental_edu_level})
### 눈에 보기 쉽게 'parental level of education' 칼럽 안에 있는 값을 변경하였다.

student_performance[['parental level of education', 'average']].groupby(['parental level of education']).mean()
### 근소한 차이지만 부모의 교육 수준이 높을수록 학생의 성적이 높다.

sns.barplot(x='parental level of education',y='average', hue = 'test preparation course', data=student_performance)
### 막대그래프로 시각회해서 보면 특히 시험 준비 과정을 완수하지 않는 학생의 경우 그러한 차이를 더욱 뚜렷하게 보여주고 있다.

**과제 2**  
> 과제 2는 데이터 고르는 것부터 난제였습니다..   
kaggle에 데이터 중 결측치 값이 많거나 혹은 이미지 데이터인 경우가 많아 데이터를 찾는 것이 다소 힘들었습니다.  
또한 제가 상상 밖의 이야기를 생각하는 것이 힘든 것인지 몰라도, 데이터를 보고 어떠한 관계를 떠올리는 것이 특히 힘들었습니다.  
그렇게 데이터를 여러번 바꾸다가 정착한 데이터가 바로 이 데이터입니다.  
단순한 데이터라 관계를 생각하는게 쉬웠고 다만 앞으로 EDA의 경우 더욱 복잡한 데이터를 다뤄보는 것이 필요하다고 느꼈습니다.  
위 데이터를 분석하는 중 식사 데이터를 보고 많이 놀랐습니다.  
평소에 끼니를 잘 챙겨 먹지만 시험 기간의 경우 끼니를 거르는 경우가 많은데 위와 같은 결과를 보고 밥의 중요성을 새삼 느꼈습니다.  
이러한 평소의 생각을 데이터를 통해 수학처럼 완전히 증명된 것은 아니지만 근거가 된다는 것으 아주 재미있었습니다.  
또한 이걸 하면서 여러 라이브러리를 다루는 방법을 좀 더 익혀야겠다는 생각이 들었습니다.
